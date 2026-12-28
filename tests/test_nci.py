"""Unit tests for NCI / RDG grid evaluation, scatter filtering, and isosurfaces."""

import os

import numpy as np
import pytest

from nci_analyzer import nci, settings
from nci_analyzer.wavefunction import read_wfn

FOLDER = os.path.join(os.path.dirname(__file__), "sample_outputs")


def load(name):
    return read_wfn(os.path.join(FOLDER, name))


def test_rdg_matches_finite_differences_and_sign_lambda2():
    wfn = load("water_dimer.wfn")
    # Midpoint of O-H...O hydrogen bond region and a general off-atom point
    o_coords = [c for s, c in zip(wfn.symbols, wfn.coords) if s == "O"]
    mid = 0.5 * (o_coords[0] + o_coords[1])
    pts = np.vstack([mid, mid + [0.3, 0.2, -0.1], [50.0, 50.0, 50.0]])

    rho, rdg, sl2 = nci.evaluate_points(wfn, pts)
    assert rho[0] > 0.005
    # Hydrogen bond region has negative lambda2 -> negative sign(lambda2)*rho
    assert sl2[0] < 0.0
    assert abs(sl2[0]) == pytest.approx(rho[0], rel=1e-12)
    # Vacuum point far away is masked cleanly
    assert rdg[2] == nci.RDG_MASK_VALUE
    assert sl2[2] == 0.0

    # Independent finite-difference check of |grad rho| and RDG at point 1
    h = 1e-5
    r0, _, hess0, _ = wfn.derivatives(pts[1:2])
    fd_grad = np.zeros(3)
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = h
        rp, _, _, _ = wfn.derivatives((pts[1] + step)[None])
        rm, _, _, _ = wfn.derivatives((pts[1] - step)[None])
        fd_grad[axis] = (rp[0] - rm[0]) / (2 * h)
    expected_rdg = nci.RDG_FACTOR * np.linalg.norm(fd_grad) / (r0[0] ** (4.0 / 3.0))
    assert rdg[1] == pytest.approx(expected_rdg, rel=1e-5)
    lam2 = np.linalg.eigvalsh(hess0[0])[1]
    assert np.sign(sl2[1]) == np.sign(lam2)


def test_water_dimer_grid_scatter_and_isosurface():
    pytest.importorskip("pyvista")
    wfn = load("water_dimer.wfn")
    seen = []
    grid = nci.compute_grid(
        wfn, spacing=0.22, margin=1.5, progress=lambda m, f: seen.append(f)
    )
    assert grid is not None
    assert seen and seen[-1] == pytest.approx(1.0)
    assert grid.rho.shape == grid.rdg.shape == grid.sign_lambda2_rho.shape

    x, y = nci.scatter_data(grid, (-0.05, 0.05), y_max=2.0)
    assert len(x) > 0
    # Hydrogen bond spike: negative sign(lambda2)*rho with low RDG
    assert ((x < -0.01) & (y < 0.5)).any()

    mesh = nci.isosurface_mesh(grid, isovalue=0.5, rho_cutoff=0.05, smooth=True)
    assert mesh is not None and mesh.n_points > 0
    assert "sign_lambda2_rho" in mesh.point_data
    assert mesh.point_data["sign_lambda2_rho"].min() < -0.01


def test_compute_grid_cancellation():
    wfn = load("h2o_631gd.wfn")
    assert (
        nci.compute_grid(wfn, spacing=0.3, margin=2.0, cancelled=lambda: True) is None
    )


def test_settings_sanitize(tmp_path):
    bad = {
        "grid_spacing": -1.0,
        "colormap": "nonexistent",
        "color_min": 0.1,
        "color_max": -0.1,
        "opacity": 0.5,
    }
    clean = settings.sanitize(bad)
    assert clean["grid_spacing"] == settings.DEFAULTS["grid_spacing"]
    assert clean["colormap"] == settings.DEFAULTS["colormap"]
    assert clean["color_min"] == settings.DEFAULTS["color_min"]
    assert clean["color_max"] == settings.DEFAULTS["color_max"]
    assert clean["opacity"] == 0.5

    p = tmp_path / "settings.json"
    settings.save_settings(clean, path=str(p))
    assert settings.load_settings(path=str(p)) == clean


def test_settings_sanitize_nonfinite():
    clean = settings.sanitize(
        {
            "scatter_dpi": float("nan"),
            "grid_spacing": float("inf"),
            "opacity": float("-inf"),
        }
    )
    assert clean["scatter_dpi"] == settings.DEFAULTS["scatter_dpi"]
    assert clean["grid_spacing"] == settings.DEFAULTS["grid_spacing"]
    assert clean["opacity"] == settings.DEFAULTS["opacity"]


def test_evaluate_points_edge_cases():
    wfn = load("h2o_631gd.wfn")
    # Empty input
    rho, rdg, sl2 = nci.evaluate_points(wfn, np.zeros((0, 3)))
    assert rho.shape == rdg.shape == sl2.shape == (0,)

    # Mid-chunk cancellation
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    calls = 0

    def cancel_after_one():
        nonlocal calls
        calls += 1
        return calls >= 2

    assert nci.evaluate_points(wfn, pts, chunk=1, cancelled=cancel_after_one) is None

    # Pure vacuum points
    vac = np.array([[100.0, 100.0, 100.0], [-100.0, -100.0, -100.0]])
    _, v_rdg, v_sl2 = nci.evaluate_points(wfn, vac)
    assert np.all(v_rdg == nci.RDG_MASK_VALUE)
    assert np.all(v_sl2 == 0.0)


def test_grid_axes_validation_and_degenerate_geometries():
    from nci_analyzer.wavefunction import Wavefunction

    wfn = load("h2o_631gd.wfn")
    for bad_spacing in (0.0, -0.2, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            nci.grid_axes(wfn, spacing=bad_spacing)
    for bad_margin in (-0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            nci.grid_axes(wfn, margin=bad_margin)

    empty = Wavefunction([], np.zeros((0, 3)), [], [], [], [], np.zeros((0, 0)), [])
    with pytest.raises(ValueError):
        nci.grid_axes(empty)

    # 1-atom molecule with margin=0 still produces at least 2 points per axis
    one_atom = Wavefunction(
        ["H"], [[0.0, 0.0, 0.0]], [1.0], [0], [1], [0.5], [[1.0]], [1.0]
    )
    axes = nci.grid_axes(one_atom, spacing=0.5, margin=0.0)
    assert all(len(ax) >= 2 for ax in axes)

    # Collinear 2-atom molecule
    collinear = Wavefunction(
        ["H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]],
        [1.0, 1.0],
        [0, 1],
        [1, 1],
        [0.5, 0.5],
        [[0.7, 0.7]],
        [2.0],
    )
    grid = nci.compute_grid(collinear, spacing=0.7, margin=0.5)
    assert grid is not None and all(n >= 2 for n in grid.shape)


def test_isosurface_mesh_edge_cases():
    pytest.importorskip("pyvista")
    wfn = load("h2o_631gd.wfn")
    grid = nci.compute_grid(wfn, spacing=0.4, margin=1.0)
    assert nci.isosurface_mesh(grid, isovalue=0.0) is None
    assert nci.isosurface_mesh(grid, isovalue=-0.5) is None
    assert nci.isosurface_mesh(grid, isovalue=nci.RDG_MASK_VALUE) is None
    assert nci.isosurface_mesh(grid, isovalue=float("nan")) is None
    assert nci.isosurface_mesh(grid, isovalue=0.5, rho_cutoff=0.0) is None


def test_disk_cache_roundtrip_and_invalidation(tmp_path):
    src = os.path.join(FOLDER, "h2o_631gd.wfn")
    wfn_copy = tmp_path / "h2o_copy.wfn"
    with open(src, "rb") as handle:
        wfn_copy.write_bytes(handle.read())

    wfn = read_wfn(str(wfn_copy))
    grid = nci.compute_grid(wfn, spacing=0.4, margin=1.0)
    cache_dir = str(tmp_path / "cache")

    saved = nci.save_cached_grid(str(wfn_copy), 0.4, 1.0, grid, cache_dir=cache_dir)
    assert saved is not None and os.path.isfile(saved)

    loaded = nci.load_cached_grid(str(wfn_copy), 0.4, 1.0, cache_dir=cache_dir)
    assert loaded is not None
    assert np.array_equal(loaded.origin, grid.origin)
    assert loaded.spacing == pytest.approx(grid.spacing)
    assert np.allclose(loaded.rho, grid.rho)
    assert np.allclose(loaded.rdg, grid.rdg)
    assert np.allclose(loaded.sign_lambda2_rho, grid.sign_lambda2_rho)

    # Invalidation on spacing/margin/version change
    assert nci.load_cached_grid(str(wfn_copy), 0.3, 1.0, cache_dir=cache_dir) is None
    assert nci.load_cached_grid(str(wfn_copy), 0.4, 2.0, cache_dir=cache_dir) is None
    assert (
        nci.load_cached_grid(
            str(wfn_copy), 0.4, 1.0, cache_dir=cache_dir, version="0.0.1"
        )
        is None
    )

    # Corrupt cache file returns None cleanly
    with open(saved, "wb") as handle:
        handle.write(b"not a valid npz file")
    assert nci.load_cached_grid(str(wfn_copy), 0.4, 1.0, cache_dir=cache_dir) is None

    # Re-save, then modify source .wfn bytes -> SHA-256 changes -> cache miss
    nci.save_cached_grid(str(wfn_copy), 0.4, 1.0, grid, cache_dir=cache_dir)
    wfn_copy.write_bytes(wfn_copy.read_bytes() + b"\n")
    assert nci.load_cached_grid(str(wfn_copy), 0.4, 1.0, cache_dir=cache_dir) is None


def test_write_cube_rdg_and_sign_lambda2_rho(tmp_path):
    wfn = load("h2o_631gd.wfn")
    grid = nci.compute_grid(wfn, spacing=0.5, margin=1.0)
    nx, ny, nz = grid.shape

    for field, arr in (("rdg", grid.rdg), ("sign_lambda2_rho", grid.sign_lambda2_rho)):
        out = tmp_path / f"h2o_{field}.cube"
        nci.write_cube(str(out), wfn, grid, field=field)
        lines = out.read_text(encoding="utf-8").splitlines()
        assert field in lines[0]

        n_atoms_line = lines[2].split()
        assert int(n_atoms_line[0]) == len(wfn.symbols)
        origin = [float(v) for v in n_atoms_line[1:4]]
        assert origin == pytest.approx(grid.origin.tolist(), abs=1e-5)

        vx = lines[3].split()
        vy = lines[4].split()
        vz = lines[5].split()
        assert (int(vx[0]), int(vy[0]), int(vz[0])) == (nx, ny, nz)
        assert float(vx[1]) == pytest.approx(grid.spacing, abs=1e-5)
        assert float(vy[2]) == pytest.approx(grid.spacing, abs=1e-5)
        assert float(vz[3]) == pytest.approx(grid.spacing, abs=1e-5)

        atom_lines = lines[6 : 6 + len(wfn.symbols)]
        assert int(atom_lines[0].split()[0]) in (1, 8)
        for line, coord in zip(atom_lines, wfn.coords):
            parsed_xyz = [float(v) for v in line.split()[2:5]]
            assert parsed_xyz == pytest.approx(coord.tolist(), abs=1e-5)

        data_lines = lines[6 + len(wfn.symbols) :]
        assert all(1 <= len(line.split()) <= 6 for line in data_lines)
        values = np.array([float(tok) for line in data_lines for tok in line.split()])
        assert values.size == grid.n_points
        assert np.allclose(values.reshape(nx, ny, nz), arr, rtol=1e-4, atol=1e-5)

    with pytest.raises(ValueError):
        nci.write_cube(str(tmp_path / "bad.cube"), wfn, grid, field="unknown")
