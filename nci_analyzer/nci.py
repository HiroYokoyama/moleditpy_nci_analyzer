"""Non-covalent interaction (NCI / RDG) calculation on 3D grids.

No Qt here. Atomic units throughout; lengths become angstrom only when building
a 3D mesh for the viewer.

Reference:
    E. R. Johnson et al., J. Am. Chem. Soc. 132, 6498-6506 (2010).
"""

from __future__ import annotations

import math
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass

import numpy as np

from . import PLUGIN_VERSION
from .wavefunction import _ELEMENTS, BOHR_TO_ANGSTROM, WfnError

_SYMBOL_TO_Z = {sym: z for z, sym in enumerate(_ELEMENTS) if sym}
_SYMBOL_TO_Z.update({"D": 1, "T": 1})

#: Prefactor 1 / (2 * (3 * pi^2)^(1/3)) for the reduced density gradient s(r).
RDG_FACTOR = 1.0 / (2.0 * (3.0 * np.pi**2) ** (1.0 / 3.0))
#: Sentinel RDG value assigned where rho is negligible or above rho_cutoff.
RDG_MASK_VALUE = 100.0
_MIN_RHO = 1e-12
#: Natural orbitals of a relaxed correlated density (MP2, CC) can have slightly
#: negative occupations. They belong to the density and are used as they are.
#: Spin-contaminated UMP2 densities reach about -0.25; far below, the file is wrong.
_MIN_OCCUPATION = -0.5
#: A lower occupation than this one gets a note; it is still used unchanged.
_UNUSUAL_OCCUPATION = -0.1
_CHUNK = 4096
_THREADS = min(4, max(1, os.cpu_count() or 1))
#: Upper bound on grid points. The grid retains three float64 arrays
#: (rho, rdg, sign_lambda2_rho) = 24 bytes/point, so 32M points retain
#: ~768 MB. Drawing adds a masked copy (8 bytes/point) and PyVista
#: point_data (16 bytes/point), and contour/smoothing copies come on
#: top of that, so peak use at the cap is well over 1.5 GB, roughly
#: 2 GB. During evaluation, slab buffers are bounded to _THREADS
#: planes at a time (24 bytes/plane-point plus the shared yz table at
#: 16 bytes/plane-point); for a very flat grid one plane can approach
#: half the total points, adding several hundred MB transiently. The
#: cap is a guard against the multi-GB allocation an unchecked fine
#: grid would request, not a guarantee of fitting in low memory.
MAX_GRID_POINTS = 32_000_000
#: Search range (bohr) for the maximum of the valence density around an atom
#: whose core electrons are not in the file.
_CORE_SEARCH = 2.5
#: The false RDG surface of that maximum ends between these multiples of its
#: radius; found by comparison with all-electron densities (see tests/README.md).
_CORE_REACH = (1.45, 1.6)
#: Number of directions in which that limit is determined.
_CORE_DIRECTIONS = 400
#: The occupations of a complete file add up to a whole number within this.
_WHOLE_ELECTRONS = 0.05


def validate_wavefunction(wfn):
    """Reject unphysical values in a loaded wavefunction.

    Kept outside the canonical wavefunction.py, which is shared verbatim
    across plugins; call right after loading.
    """
    if len(wfn.coords) == 0:
        raise WfnError("The file contains no atoms.")
    if len(wfn.exponents) == 0:
        raise WfnError("The file contains no primitive basis functions.")
    if len(wfn.occupations) == 0:
        raise WfnError("The file contains no molecular orbitals.")
    for name, values in (
        ("coordinates", wfn.coords),
        ("charges", wfn.charges),
        ("exponents", wfn.exponents),
        ("coefficients", wfn.coefficients),
        ("occupations", wfn.occupations),
        ("core exponents", wfn.core_exponents),
        ("core coefficients", wfn.core_coefficients),
    ):
        if not np.isfinite(values).all():
            raise WfnError(f"The {name} of the file are not finite numbers.")
    if (wfn.exponents <= 0).any():
        raise WfnError("The file has a Gaussian exponent that is not positive.")
    if (wfn.occupations < _MIN_OCCUPATION).any():
        raise WfnError("The file has a negative orbital occupation.")
    if (wfn.core_exponents <= 0).any():
        raise WfnError("The file has a core-density exponent that is not positive.")
    return wfn


def _occupation_note(wfn):
    """Say that the file holds an unusually negative occupation, or return ""."""
    lowest = float(wfn.occupations.min(initial=0.0))
    if lowest >= _UNUSUAL_OCCUPATION:
        return ""
    return (
        f"The file has a natural occupation of {lowest:.2f}. That is typical of a relaxed "
        "density of a spin-contaminated reference such as UHF, so the density "
        "may be poor."
    )


def missing_electrons_note(wfn):
    """Say why the density of the file is doubtful, or return ""."""
    total = wfn.electrons
    if wfn.alpha_electrons is not None and wfn.beta_electrons is not None:
        stated = wfn.alpha_electrons + wfn.beta_electrons
        # The stated number may include the electrons of the core density.
        if min(abs(stated - total), abs(stated - wfn.all_electrons)) > (
            _WHOLE_ELECTRONS
        ):
            return (
                f"The orbitals hold {total:.2f} electrons, but the file states "
                f"{stated:g}: occupied orbitals are missing, so the density and "
                "all results may be wrong."
            )
    if abs(total - round(total)) > _WHOLE_ELECTRONS:
        return (
            f"The orbitals hold {total:.2f} electrons, not a whole number: the file "
            "may lack occupied orbitals, so the density and all results may be wrong."
        )
    return _occupation_note(wfn)


@dataclass
class NciGrid:
    """Reduced density gradient and sign(lambda2)*rho on a 3D Cartesian grid."""

    origin: np.ndarray  # bohr, shape (3,)
    spacing: float  # bohr
    rho: np.ndarray  # shape (nx, ny, nz)
    rdg: np.ndarray  # shape (nx, ny, nz)
    sign_lambda2_rho: np.ndarray  # shape (nx, ny, nz)
    #: (center, limits in the directions of _sphere()) in bohr, for each atom
    #: whose missing core leaves a false shell
    core_regions: tuple = ()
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
    if chunk <= 0:
        raise ValueError("Chunk size must be positive.")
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
    if nx * ny * nz > MAX_GRID_POINTS:
        raise ValueError(
            f"Grid would hold {nx * ny * nz:,} points; increase the spacing "
            f"or reduce the margin (limit {MAX_GRID_POINTS:,})."
        )
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    yz = np.column_stack([yy.ravel(), zz.ravel()])
    del yy, zz
    plane_n = len(yz)

    def eval_slab(ix):
        if cancelled is not None and cancelled():
            return None
        rho = np.empty(plane_n, dtype=float)
        rdg = np.empty(plane_n, dtype=float)
        sl2 = np.empty(plane_n, dtype=float)
        for start in range(0, plane_n, _CHUNK):
            end = min(start + _CHUNK, plane_n)
            pts = np.empty((end - start, 3), dtype=float)
            pts[:, 0] = xs[ix]
            pts[:, 1:] = yz[start:end]
            evaluated = evaluate_points(wfn, pts, cancelled=cancelled)
            if evaluated is None:
                return None
            rho[start:end], rdg[start:end], sl2[start:end] = evaluated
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

    # Keep only a bounded number of slabs in flight so completed slab
    # buffers cannot accumulate to a second copy of the whole grid.
    done = 0
    next_ix = 0
    with ThreadPoolExecutor(max_workers=_THREADS) as pool:
        pending = set()
        while next_ix < nx or pending:
            while next_ix < nx and len(pending) < _THREADS:
                pending.add(pool.submit(eval_slab, next_ix))
                next_ix += 1
            if cancelled is not None and cancelled():
                for fut in pending:
                    fut.cancel()
                return None
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                res = fut.result()
                if res is None:
                    for other in pending:
                        other.cancel()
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
        core_regions=missing_core_regions(wfn),
    )


def _sphere():
    """Evenly spread unit vectors, shape (_CORE_DIRECTIONS, 3)."""
    k = np.arange(_CORE_DIRECTIONS) + 0.5
    z = 1.0 - 2.0 * k / _CORE_DIRECTIONS
    turn = np.pi * (1.0 + 5.0**0.5) * k
    flat = np.sqrt(1.0 - z * z)
    return np.column_stack([flat * np.cos(turn), flat * np.sin(turn), z])


def missing_core_regions(wfn):
    """Regions (center, limits) in bohr where the density lacks an ECP core.

    Without the core, the density of the valence electrons has a maximum on a
    shell around the nucleus. Its gradient vanishes there, which would give a
    closed RDG surface around the atom that the complete density does not have.
    Outwards from the shell the RDG rises. Where it falls again, a real contact
    or bond begins, so the region ends there in that direction.
    """
    missing = wfn.missing_cores()
    if not missing:
        return ()
    directions = _sphere()
    radii = np.arange(0.0, _CORE_SEARCH, 0.02)
    regions = []
    for index in missing:
        center = wfn.coords[index]
        some = directions[:: _CORE_DIRECTIONS // 40]
        rays = center + radii[:, None, None] * some
        rho = wfn.density(rays.reshape(-1, 3)).reshape(len(radii), -1)
        peak = (rho[1:-1] > rho[:-2]) & (rho[1:-1] >= rho[2:]) & (rho[1:-1] > 1e-3)
        found = peak.any(axis=0)
        # A shell is there in most directions. Fewer maxima are those of neighbours,
        # as around a cation without valence electrons.
        if 2 * found.sum() <= len(some):
            continue
        first = radii[1:-1][peak.argmax(axis=0)[found]].min()
        ends = first * np.linspace(*_CORE_REACH, 7)
        rays = center + ends[:, None, None] * directions
        rdg = evaluate_points(wfn, rays.reshape(-1, 3))[1].reshape(len(ends), -1)
        rising = np.logical_and.accumulate(rdg[1:] >= rdg[:-1], axis=0)
        regions.append((center.copy(), ends[rising.sum(axis=0)]))
    return tuple(regions)


def _mask_cores(rdg, grid):
    """Set *rdg* to RDG_MASK_VALUE in the core regions of *grid*, in place."""
    for center, limits in grid.core_regions:
        offset = (center - grid.origin) / grid.spacing
        reach = limits.max() / grid.spacing
        low = np.maximum(np.ceil(offset - reach).astype(int), 0)
        high = np.minimum(np.floor(offset + reach).astype(int) + 1, grid.shape)
        if (high <= low).any():
            continue
        box = rdg[tuple(slice(a, b) for a, b in zip(low, high))]
        directions = _sphere()
        for ix in range(box.shape[0]):  # one plane at a time, to save memory
            y, z = np.meshgrid(
                *(np.arange(low[i], high[i]) for i in (1, 2)), indexing="ij"
            )
            shift = np.stack([np.full(y.shape, low[0] + ix), y, z], axis=-1) - offset
            distance = np.linalg.norm(shift, axis=-1)
            near = distance <= reach
            nearest = (shift[near] @ directions.T).argmax(axis=1)
            inside = distance[near] * grid.spacing <= limits[nearest]
            box[ix][near] = np.where(inside, RDG_MASK_VALUE, box[ix][near])
    return rdg


def masked_rdg(grid, rho_cutoff):
    """RDG of *grid* without regions above *rho_cutoff* and without missing cores."""
    values = np.where(grid.rho <= float(rho_cutoff), grid.rdg, RDG_MASK_VALUE)
    return _mask_cores(values, grid)


def scatter_data(grid, x_range=(-0.05, 0.05), y_max=2.0, rho_cutoff=None):
    """Return (sign_lambda2_rho, rdg) 1D arrays filtered for 2D NCI scatter plots."""
    x_lo, x_hi = sorted((float(x_range[0]), float(x_range[1])))
    x = grid.sign_lambda2_rho.ravel()
    if rho_cutoff is None:
        y = grid.rdg.ravel()
    else:
        y = masked_rdg(grid, rho_cutoff).ravel()
    mask = (x >= x_lo) & (x <= x_hi) & (y <= float(y_max)) & (y < RDG_MASK_VALUE)
    return x[mask], y[mask]


def isosurface_mesh(grid, isovalue=0.5, rho_cutoff=0.05, smooth=True):
    """Build a PyVista PolyData RDG isosurface colored by sign(lambda2)*rho (Angstrom).

    Points with rho > *rho_cutoff* are masked out (RDG = RDG_MASK_VALUE) so covalent
    bonds are not drawn as non-covalent interaction surfaces. So are the points
    around atoms whose core electrons are not in the file.
    Returns None if the isosurface is empty.
    """
    iso = float(isovalue)
    if not math.isfinite(iso) or iso <= 0.0 or iso >= RDG_MASK_VALUE:
        return None
    import pyvista as pv

    vol = pv.ImageData(
        dimensions=grid.shape,
        spacing=(grid.spacing * BOHR_TO_ANGSTROM,) * 3,
        origin=tuple(grid.origin * BOHR_TO_ANGSTROM),
    )
    vol.point_data["rdg"] = masked_rdg(grid, rho_cutoff).ravel(order="F")
    vol.point_data["sign_lambda2_rho"] = grid.sign_lambda2_rho.ravel(order="F")
    surf = vol.contour([iso], scalars="rdg")
    if surf.n_points == 0 or surf.n_cells == 0:
        return None
    if smooth:
        surf = surf.smooth_taubin(n_iter=15, pass_band=0.1)
    return surf


def write_cube(path, wfn, grid, field="rdg", rho_cutoff=None):
    """Export *grid* (*field*: 'rdg' or 'sign_lambda2_rho') in Gaussian .cube format.

    Coordinates, origin, and voxel step vectors are written in Bohr.
    When *field* is ``'rdg'`` and *rho_cutoff* is provided, points with
    ``rho > rho_cutoff`` and those around atoms without core density are masked
    with ``RDG_MASK_VALUE`` to match the 3D isosurface.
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
    cutoff = None
    if field == "rdg" and rho_cutoff is not None:
        cutoff = float(rho_cutoff)
        if not math.isfinite(cutoff) or cutoff < 0.0:
            raise ValueError("rho_cutoff must be finite and non-negative.")
        values = masked_rdg(grid, cutoff)
    nx, ny, nz = grid.shape
    ox, oy, oz = (float(v) for v in grid.origin)
    step = float(grid.spacing)
    n_atoms = len(wfn.symbols)

    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"NCI Analyzer v{PLUGIN_VERSION} - {field}\n")
        grid_comment = f"Grid: {nx} x {ny} x {nz}, spacing {step:.6f} bohr"
        if cutoff is not None:
            grid_comment += f", rho_cutoff {cutoff:.6f}"
        handle.write(grid_comment + "\n")
        handle.write(f"{n_atoms:5d}{ox:12.6f}{oy:12.6f}{oz:12.6f}\n")
        handle.write(f"{nx:5d}{step:12.6f}{0.0:12.6f}{0.0:12.6f}\n")
        handle.write(f"{ny:5d}{0.0:12.6f}{step:12.6f}{0.0:12.6f}\n")
        handle.write(f"{nz:5d}{0.0:12.6f}{0.0:12.6f}{step:12.6f}\n")
        for symbol, charge, coord in zip(wfn.symbols, wfn.charges, wfn.coords):
            q = float(charge)
            if q <= 0.0:
                atomic_num = 0
            else:
                atomic_num = _SYMBOL_TO_Z.get(symbol, max(0, round(q)))
            x, y, z = (float(v) for v in coord)
            handle.write(f"{atomic_num:5d}{q:12.6f}{x:12.6f}{y:12.6f}{z:12.6f}\n")
        for ix in range(nx):
            for iy in range(ny):
                row = values[ix, iy]
                for iz in range(0, nz, 6):
                    chunk = row[iz : iz + 6]
                    handle.write("".join(f"{float(v):14.5E}" for v in chunk) + "\n")
