"""Non-covalent interaction (NCI / RDG) calculation on 3D grids.

No Qt here. Atomic units throughout; lengths become angstrom only when building
a 3D mesh for the viewer.

Reference:
    E. R. Johnson et al., J. Am. Chem. Soc. 132, 6498-6506 (2010).
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import PLUGIN_VERSION
from .wavefunction import _ELEMENTS, BOHR_TO_ANGSTROM

_LOG = logging.getLogger(__name__)
#: Default directory for cached NCI grids.
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".moleditpy", "nci_analyzer", "cache")
_SYMBOL_TO_Z = {sym: z for z, sym in enumerate(_ELEMENTS) if sym}
_SYMBOL_TO_Z.update({"D": 1, "T": 1})

#: Prefactor 1 / (2 * (3 * pi^2)^(1/3)) for the reduced density gradient s(r).
RDG_FACTOR = 1.0 / (2.0 * (3.0 * np.pi**2) ** (1.0 / 3.0))
#: Sentinel RDG value assigned where rho is negligible or above rho_cutoff.
RDG_MASK_VALUE = 100.0
_MIN_RHO = 1e-12
_CHUNK = 4096
_THREADS = min(4, max(1, os.cpu_count() or 1))


@dataclass
class NciGrid:
    """Reduced density gradient and sign(lambda2)*rho on a 3D Cartesian grid."""

    origin: np.ndarray  # bohr, shape (3,)
    spacing: float  # bohr
    rho: np.ndarray  # shape (nx, ny, nz)
    rdg: np.ndarray  # shape (nx, ny, nz)
    sign_lambda2_rho: np.ndarray  # shape (nx, ny, nz)
    version: str = PLUGIN_VERSION

    @property
    def shape(self):
        return self.rho.shape

    @property
    def n_points(self):
        return int(self.rho.size)


def evaluate_points(wfn, points, chunk=_CHUNK, cancelled=None):
    """Return (rho, rdg, sign_lambda2_rho) at *points* (bohr, shape (N, 3)).

    Where rho <= 1e-12, rdg is set to RDG_MASK_VALUE (100.0) and
    sign_lambda2_rho to 0.0 so vacuum points never generate spurious contours.
    Returns None if *cancelled* returns True between chunks.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    n = len(pts)
    rho_out = np.empty(n, dtype=float)
    rdg_out = np.empty(n, dtype=float)
    sl2_out = np.empty(n, dtype=float)
    for start in range(0, n, chunk):
        if cancelled is not None and cancelled():
            return None
        end = min(start + chunk, n)
        rho, grad, hessian, _ = wfn.derivatives(pts[start:end])
        grad_norm = np.linalg.norm(grad, axis=1)
        valid = rho > _MIN_RHO
        rdg = np.full(len(rho), RDG_MASK_VALUE, dtype=float)
        sl2 = np.zeros(len(rho), dtype=float)
        if valid.any():
            r_val = rho[valid]
            rdg[valid] = np.minimum(
                RDG_FACTOR * grad_norm[valid] / (r_val ** (4.0 / 3.0)),
                RDG_MASK_VALUE,
            )
            eigvals = np.linalg.eigvalsh(hessian[valid])
            lam2 = eigvals[:, 1]
            sign = np.where(lam2 < 0.0, -1.0, np.where(lam2 > 0.0, 1.0, 0.0))
            sl2[valid] = sign * r_val
        rho_out[start:end] = rho
        rdg_out[start:end] = rdg
        sl2_out[start:end] = sl2
    return rho_out, rdg_out, sl2_out


def grid_axes(wfn, spacing=0.20, margin=3.0):
    """Cartesian grid axes (x, y, z) in bohr covering *wfn* plus *margin*."""
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("Grid spacing must be positive.")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Grid margin must be non-negative.")
    if len(wfn.coords) == 0:
        raise ValueError("Wavefunction contains no atoms.")
    lo = wfn.coords.min(axis=0) - margin
    hi = wfn.coords.max(axis=0) + margin
    counts = np.maximum(np.ceil((hi - lo) / spacing).astype(int) + 1, 2)
    axes = [lo[i] + spacing * np.arange(counts[i]) for i in range(3)]
    return axes


def compute_grid(wfn, spacing=0.20, margin=3.0, progress=None, cancelled=None):
    """Evaluate NCI quantities on a regular 3D grid covering *wfn*.

    *progress* receives (stage_text, fraction in [0, 1]).
    *cancelled* is an optional zero-argument callable returning True to abort.
    Returns an NciGrid, or None if cancelled.
    """
    xs, ys, zs = grid_axes(wfn, spacing=spacing, margin=margin)
    nx, ny, nz = len(xs), len(ys), len(zs)
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    yz = np.column_stack([yy.ravel(), zz.ravel()])
    plane_n = len(yz)

    def eval_slab(ix):
        if cancelled is not None and cancelled():
            return None
        pts = np.empty((plane_n, 3), dtype=float)
        pts[:, 0] = xs[ix]
        pts[:, 1:] = yz
        evaluated = evaluate_points(wfn, pts, cancelled=cancelled)
        if evaluated is None:
            return None
        rho, rdg, sl2 = evaluated
        return (
            ix,
            rho.reshape(ny, nz),
            rdg.reshape(ny, nz),
            sl2.reshape(ny, nz),
        )

    rho_grid = np.empty((nx, ny, nz), dtype=float)
    rdg_grid = np.empty((nx, ny, nz), dtype=float)
    sl2_grid = np.empty((nx, ny, nz), dtype=float)
    if progress is not None:
        progress("Evaluating NCI grid...", 0.0)

    done = 0
    with ThreadPoolExecutor(max_workers=_THREADS) as pool:
        futures = [pool.submit(eval_slab, ix) for ix in range(nx)]
        for fut in futures:
            if cancelled is not None and cancelled():
                for pending in futures:
                    pending.cancel()
                return None
            res = fut.result()
            if res is None:
                return None
            ix, r_s, g_s, s_s = res
            rho_grid[ix] = r_s
            rdg_grid[ix] = g_s
            sl2_grid[ix] = s_s
            done += 1
            if progress is not None:
                progress("Evaluating NCI grid...", done / nx)

    origin = np.array([xs[0], ys[0], zs[0]], dtype=float)
    return NciGrid(
        origin=origin,
        spacing=float(spacing),
        rho=rho_grid,
        rdg=rdg_grid,
        sign_lambda2_rho=sl2_grid,
    )


def scatter_data(grid, x_range=(-0.05, 0.05), y_max=2.0, rho_cutoff=None):
    """Return (sign_lambda2_rho, rdg) 1D arrays filtered for 2D NCI scatter plots."""
    x_lo, x_hi = sorted((float(x_range[0]), float(x_range[1])))
    x = grid.sign_lambda2_rho.ravel()
    y = grid.rdg.ravel()
    mask = (x >= x_lo) & (x <= x_hi) & (y <= float(y_max)) & (y < RDG_MASK_VALUE)
    if rho_cutoff is not None:
        mask &= grid.rho.ravel() <= float(rho_cutoff)
    return x[mask], y[mask]


def isosurface_mesh(grid, isovalue=0.5, rho_cutoff=0.05, smooth=True):
    """Build a PyVista PolyData RDG isosurface colored by sign(lambda2)*rho (Angstrom).

    Points with rho > *rho_cutoff* are masked out (RDG = RDG_MASK_VALUE) so covalent
    bonds are not drawn as non-covalent interaction surfaces.
    Returns None if the isosurface is empty.
    """
    iso = float(isovalue)
    if not math.isfinite(iso) or iso <= 0.0 or iso >= RDG_MASK_VALUE:
        return None
    import pyvista as pv

    masked_rdg = np.where(grid.rho <= float(rho_cutoff), grid.rdg, RDG_MASK_VALUE)
    vol = pv.ImageData(
        dimensions=grid.shape,
        spacing=(grid.spacing * BOHR_TO_ANGSTROM,) * 3,
        origin=tuple(grid.origin * BOHR_TO_ANGSTROM),
    )
    vol.point_data["rdg"] = masked_rdg.ravel(order="F")
    vol.point_data["sign_lambda2_rho"] = grid.sign_lambda2_rho.ravel(order="F")
    surf = vol.contour([iso], scalars="rdg")
    if surf.n_points == 0 or surf.n_cells == 0:
        return None
    if smooth:
        surf = surf.smooth(n_iter=15, relaxation_factor=0.1)
    return surf


def cache_key(path, spacing, margin, version=PLUGIN_VERSION):
    """Return a SHA-256 hex key for *path*, (*spacing*, *margin*) and *version*."""
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            hasher.update(block)
    params = f"|{float(spacing):.6f}|{float(margin):.6f}|{version}".encode()
    hasher.update(params)
    return hasher.hexdigest()


def cache_path(path, spacing, margin, cache_dir=CACHE_DIR, version=PLUGIN_VERSION):
    """Return the .npz cache file path for a wavefunction and grid parameters."""
    key = cache_key(path, spacing, margin, version=version)
    return os.path.join(cache_dir, f"{key}.npz")


def load_cached_grid(
    path, spacing, margin, cache_dir=CACHE_DIR, version=PLUGIN_VERSION
):
    """Load a previously cached NciGrid if present and valid, else return None."""
    if not path or not os.path.isfile(path):
        return None
    try:
        target = cache_path(path, spacing, margin, cache_dir=cache_dir, version=version)
    except OSError:
        return None
    if not os.path.isfile(target):
        return None
    try:
        with np.load(target, allow_pickle=False) as data:
            stored_version = str(data["version"].item())
            if stored_version != str(version):
                return None
            origin = np.asarray(data["origin"], dtype=float)
            spacing_val = float(data["spacing"].item())
            rho = np.asarray(data["rho"], dtype=float)
            rdg = np.asarray(data["rdg"], dtype=float)
            sl2 = np.asarray(data["sign_lambda2_rho"], dtype=float)
            if (
                origin.shape != (3,)
                or rho.ndim != 3
                or not (rho.shape == rdg.shape == sl2.shape)
            ):
                return None
            return NciGrid(
                origin=origin,
                spacing=spacing_val,
                rho=rho,
                rdg=rdg,
                sign_lambda2_rho=sl2,
                version=stored_version,
            )
    except (OSError, ValueError, KeyError, EOFError) as exc:
        _LOG.warning("NCI Analyzer: ignoring unreadable cache %s: %s", target, exc)
        return None


def save_cached_grid(
    path, spacing, margin, grid, cache_dir=CACHE_DIR, version=PLUGIN_VERSION
):
    """Save *grid* to the disk cache. Returns the cache file path, or None on failure."""
    if not path or not os.path.isfile(path) or grid is None:
        return None
    tmp_path = None
    try:
        target = cache_path(path, spacing, margin, cache_dir=cache_dir, version=version)
        os.makedirs(cache_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=cache_dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                np.savez_compressed(
                    handle,
                    origin=np.asarray(grid.origin, dtype=float),
                    spacing=np.array(float(grid.spacing), dtype=float),
                    rho=np.asarray(grid.rho, dtype=float),
                    rdg=np.asarray(grid.rdg, dtype=float),
                    sign_lambda2_rho=np.asarray(grid.sign_lambda2_rho, dtype=float),
                    version=np.array(str(version)),
                )
        except Exception:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
        os.replace(tmp_path, target)
        return target
    except OSError as exc:
        _LOG.warning("NCI Analyzer: failed to save grid cache: %s", exc)
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        return None


def write_cube(path, wfn, grid, field="rdg"):
    """Export *grid* (*field*: 'rdg' or 'sign_lambda2_rho') in Gaussian .cube format.

    Coordinates, origin, and voxel step vectors are written in Bohr.
    """
    fields = {
        "rdg": grid.rdg,
        "sign_lambda2_rho": grid.sign_lambda2_rho,
    }
    if field not in fields:
        raise ValueError(
            f"Unknown cube field {field!r}; expected one of {tuple(fields)}."
        )
    values = fields[field]
    nx, ny, nz = grid.shape
    ox, oy, oz = (float(v) for v in grid.origin)
    step = float(grid.spacing)
    n_atoms = len(wfn.symbols)

    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"NCI Analyzer v{PLUGIN_VERSION} - {field}\n")
        handle.write(f"Grid: {nx} x {ny} x {nz}, spacing {step:.6f} bohr\n")
        handle.write(f"{n_atoms:5d}{ox:12.6f}{oy:12.6f}{oz:12.6f}\n")
        handle.write(f"{nx:5d}{step:12.6f}{0.0:12.6f}{0.0:12.6f}\n")
        handle.write(f"{ny:5d}{0.0:12.6f}{step:12.6f}{0.0:12.6f}\n")
        handle.write(f"{nz:5d}{0.0:12.6f}{0.0:12.6f}{step:12.6f}\n")
        for symbol, charge, coord in zip(wfn.symbols, wfn.charges, wfn.coords):
            atomic_num = _SYMBOL_TO_Z.get(symbol, max(0, round(float(charge))))
            x, y, z = (float(v) for v in coord)
            handle.write(
                f"{atomic_num:5d}{float(charge):12.6f}{x:12.6f}{y:12.6f}{z:12.6f}\n"
            )
        for ix in range(nx):
            for iy in range(ny):
                row = values[ix, iy]
                for iz in range(0, nz, 6):
                    chunk = row[iz : iz + 6]
                    handle.write("".join(f"{float(v):13.5E}" for v in chunk) + "\n")
