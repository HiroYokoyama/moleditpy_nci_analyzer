"""Non-covalent interaction (NCI / RDG) calculation on 3D grids.

No Qt here. Atomic units throughout; lengths become angstrom only when building
a 3D mesh for the viewer.

Reference:
    E. R. Johnson et al., J. Am. Chem. Soc. 132, 6498-6506 (2010).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import PLUGIN_VERSION
from .wavefunction import BOHR_TO_ANGSTROM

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


def evaluate_points(wfn, points, chunk=_CHUNK):
    """Return (rho, rdg, sign_lambda2_rho) at *points* (bohr, shape (N, 3)).

    Where rho <= 1e-12, rdg is set to RDG_MASK_VALUE (100.0) and
    sign_lambda2_rho to 0.0 so vacuum points never generate spurious contours.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    n = len(pts)
    rho_out = np.empty(n, dtype=float)
    rdg_out = np.empty(n, dtype=float)
    sl2_out = np.empty(n, dtype=float)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        rho, grad, hessian, _ = wfn.derivatives(pts[start:end])
        grad_norm = np.linalg.norm(grad, axis=1)
        valid = rho > _MIN_RHO
        rdg = np.full(len(rho), RDG_MASK_VALUE, dtype=float)
        if valid.any():
            r_val = rho[valid]
            rdg[valid] = np.minimum(
                RDG_FACTOR * grad_norm[valid] / (r_val ** (4.0 / 3.0)),
                RDG_MASK_VALUE,
            )
        eigvals = np.linalg.eigvalsh(hessian)
        lam2 = eigvals[:, 1]
        sign = np.where(lam2 < 0.0, -1.0, np.where(lam2 > 0.0, 1.0, 0.0))
        sl2 = np.where(valid, sign * rho, 0.0)
        rho_out[start:end] = rho
        rdg_out[start:end] = rdg
        sl2_out[start:end] = sl2
    return rho_out, rdg_out, sl2_out


def grid_axes(wfn, spacing=0.20, margin=3.0):
    """Cartesian grid axes (x, y, z) in bohr covering *wfn* plus *margin*."""
    if spacing <= 0:
        raise ValueError("Grid spacing must be positive.")
    if margin < 0:
        raise ValueError("Grid margin must be non-negative.")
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
        rho, rdg, sl2 = evaluate_points(wfn, pts)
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
    import pyvista as pv

    masked_rdg = np.where(grid.rho <= float(rho_cutoff), grid.rdg, RDG_MASK_VALUE)
    vol = pv.ImageData(
        dimensions=grid.shape,
        spacing=(grid.spacing * BOHR_TO_ANGSTROM,) * 3,
        origin=tuple(grid.origin * BOHR_TO_ANGSTROM),
    )
    vol.point_data["rdg"] = masked_rdg.ravel(order="F")
    vol.point_data["sign_lambda2_rho"] = grid.sign_lambda2_rho.ravel(order="F")
    surf = vol.contour([float(isovalue)], scalars="rdg")
    if surf.n_points == 0:
        return None
    if smooth and surf.n_cells > 0:
        surf = surf.smooth(n_iter=15, relaxation_factor=0.1)
    return surf
