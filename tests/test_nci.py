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
