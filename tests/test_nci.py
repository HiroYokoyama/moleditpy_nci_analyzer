"""Unit tests for NCI / RDG grid evaluation, scatter filtering, and isosurfaces."""

import gzip
import os

import numpy as np
import pytest

from nci_analyzer import nci, settings
from nci_analyzer.wavefunction import parse_wfn, read_wfn

FOLDER = os.path.join(os.path.dirname(__file__), "sample_outputs")


def load(name):
    if name.endswith(".gz"):
        with gzip.open(os.path.join(FOLDER, name), "rt") as handle:
            return parse_wfn(handle.read())
    return read_wfn(os.path.join(FOLDER, name))


def test_capital_label_of_an_ecp_atom_from_gamess():
    """GAMESS, BiH3, RHF/SBKJC: "BI" with charge 5 is bismuth, not boron."""
    wfn = load("gamess_bih3_sbkjc.wfn")
    assert wfn.symbols == ["Bi", "H", "H", "H"]
    assert wfn.missing_cores() == [0]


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


def test_no_disk_cache_api():
    assert not hasattr(nci, "CACHE_DIR")
    assert not hasattr(nci, "load_cached_grid")
    assert not hasattr(nci, "save_cached_grid")


def test_evaluate_points_rejects_nonpositive_chunk():
    wfn = load("h2o_631gd.wfn")
    for chunk in (0, -1):
        with pytest.raises(ValueError):
            nci.evaluate_points(wfn, [[0.0, 0.0, 0.0]], chunk=chunk)


def test_compute_grid_rejects_oversized_grid():
    wfn = load("h2o_631gd.wfn")
    with pytest.raises(ValueError, match="points"):
        nci.compute_grid(wfn, spacing=0.05, margin=10.0)


def test_grid_cap_allows_large_systems_but_bounds_memory(monkeypatch):
    # A ~50 bohr system at spacing 0.2 / margin 3 needs ~22M points and
    # must stay computable; retained memory is 24 bytes/point (3 float64).
    assert nci.MAX_GRID_POINTS >= 22_000_000
    assert nci.MAX_GRID_POINTS * 24 < 1_000_000_000
    wfn = load("h2o_631gd.wfn")
    monkeypatch.setattr(nci, "MAX_GRID_POINTS", 1000)
    with pytest.raises(ValueError, match=r"increase the spacing.*limit 1,000"):
        nci.compute_grid(wfn, spacing=0.2, margin=1.0)


def test_validate_wavefunction_rejects_unphysical_values():
    from nci_analyzer.wavefunction import Wavefunction, WfnError

    cases = [
        Wavefunction(["H"], [[0, 0, 0]], [1], [0], [1], [-0.5], [[1.0]], [1.0]),
        Wavefunction(["H"], [[0, 0, 0]], [1], [0], [1], [0.5], [[1.0]], [-1.0]),
        Wavefunction(["H"], [[0, 0, 0]], [1], [0], [1], [0.5], [[float("nan")]], [1.0]),
    ]
    for wfn in cases:
        with pytest.raises(WfnError):
            nci.validate_wavefunction(wfn)
    good = load("h2o_631gd.wfn")
    assert nci.validate_wavefunction(good) is good


def test_slightly_negative_natural_occupations_are_accepted_and_kept():
    # Gaussian MP2 with Density=Current: natural orbitals of the relaxed density.
    wfn = load("h2o_mp2.wfn")
    assert wfn.occupations.min() == pytest.approx(-0.0004511, abs=1e-9)
    assert nci.validate_wavefunction(wfn) is wfn
    assert wfn.occupations.min() == pytest.approx(-0.0004511, abs=1e-9)

    rng = np.random.default_rng(3)
    pts = wfn.coords[rng.integers(3, size=60)] + rng.normal(0.0, 1.0, (60, 3))
    rho, rdg, sl2 = nci.evaluate_points(wfn, pts)
    phi = wfn._orbitals(pts, 0)[0]
    assert np.allclose(rho, (phi**2) @ wfn.occupations, rtol=1e-12, atol=0.0)
    assert np.isfinite(rdg).all() and np.isfinite(sl2).all()


def test_points_of_negative_density_are_masked():
    from nci_analyzer.wavefunction import Wavefunction, WfnError

    # The diffuse orbital with the negative occupation wins far from the nucleus.
    wfn = Wavefunction(
        ["H"], [[0, 0, 0]], [1], [0, 0], [1, 1], [1.0, 0.1], np.eye(2), [2.0, -0.05]
    )
    assert nci.validate_wavefunction(wfn) is wfn
    rho, rdg, sl2 = nci.evaluate_points(wfn, [[0.5, 0, 0], [3.0, 0, 0]])
    assert rho[0] > 0.0 > rho[1]
    assert rdg[0] < nci.RDG_MASK_VALUE
    assert rdg[1] == nci.RDG_MASK_VALUE
    assert sl2[1] == 0.0

    wfn.occupations[1] = -0.51
    with pytest.raises(WfnError, match="negative orbital occupation"):
        nci.validate_wavefunction(wfn)


def test_occupations_of_a_spin_contaminated_density_are_accepted_with_a_note():
    # UMP2 of the pyridine cation reaches -0.25 with a whole number of electrons.
    wfn = load("h2o_mp2.wfn")
    assert nci.missing_electrons_note(wfn) == ""
    wfn.occupations[[0, -1]] += (0.25, -0.25)
    assert nci.validate_wavefunction(wfn) is wfn
    assert "occupation of -0.25" in nci.missing_electrons_note(wfn)


def test_validate_wavefunction_rejects_empty_structures():
    from nci_analyzer.wavefunction import Wavefunction, WfnError

    no_atoms = Wavefunction([], np.zeros((0, 3)), [], [], [], [], np.zeros((0, 0)), [])
    no_prims = Wavefunction(
        ["H"], [[0.0, 0.0, 0.0]], [1.0], [], [], [], np.zeros((1, 0)), [1.0]
    )
    no_mos = Wavefunction(
        ["H"], [[0.0, 0.0, 0.0]], [1.0], [0], [1], [0.5], np.zeros((0, 1)), []
    )
    for bad in (no_atoms, no_prims, no_mos):
        with pytest.raises(WfnError):
            nci.validate_wavefunction(bad)


def test_validate_wavefunction_rejects_unphysical_core_density():
    import numpy as np

    from nci_analyzer.wavefunction import WfnError

    for exponents, coefficients in (
        ([-1.0], [1.0]),
        ([0.0], [1.0]),
        ([float("nan")], [1.0]),
        ([1.0], [float("inf")]),
        ([1.0], [float("nan")]),
    ):
        wfn = load("h2o_631gd.wfn")
        wfn.core_centers = np.array([0])
        wfn.core_exponents = np.array(exponents)
        wfn.core_coefficients = np.array(coefficients)
        with pytest.raises(WfnError):
            nci.validate_wavefunction(wfn)
    # A negative fit coefficient is legitimate; only exponents must be > 0.
    wfn = load("h2o_631gd.wfn")
    wfn.core_centers = np.array([0, 0])
    wfn.core_exponents = np.array([5.0, 1.0])
    wfn.core_coefficients = np.array([2.0, -0.1])
    assert nci.validate_wavefunction(wfn) is wfn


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


def test_write_cube_negative_three_digit_exponent_and_rho_cutoff(tmp_path):
    wfn = load("h2o_631gd.wfn")
    grid = nci.compute_grid(wfn, spacing=0.5, margin=1.0)
    nx, ny, nz = grid.shape

    # Negative values with 3-digit exponents (-1.23456E-120) must never fuse
    # into the preceding token (14-char field guarantees leading whitespace).
    tiny_sl2 = np.full_like(grid.sign_lambda2_rho, -1.23456e-120)
    tiny_grid = nci.NciGrid(
        origin=grid.origin,
        spacing=grid.spacing,
        rho=grid.rho,
        rdg=grid.rdg,
        sign_lambda2_rho=tiny_sl2,
    )
    out_tiny = tmp_path / "tiny.cube"
    nci.write_cube(str(out_tiny), wfn, tiny_grid, field="sign_lambda2_rho")
    lines = out_tiny.read_text(encoding="utf-8").splitlines()
    data_lines = lines[6 + len(wfn.symbols) :]
    tokens = [tok for line in data_lines for tok in line.split()]
    assert len(tokens) == grid.n_points
    parsed = np.array([float(tok) for tok in tokens])
    assert np.allclose(parsed, -1.23456e-120, rtol=1e-4, atol=0.0)

    # Optional rho_cutoff masks rho > rho_cutoff with RDG_MASK_VALUE for RDG.
    cutoff = 0.05
    assert (grid.rho > cutoff).any() and (grid.rho <= cutoff).any()
    out_masked = tmp_path / "masked_rdg.cube"
    nci.write_cube(str(out_masked), wfn, grid, field="rdg", rho_cutoff=cutoff)
    m_lines = out_masked.read_text(encoding="utf-8").splitlines()
    m_data = np.array(
        [float(tok) for line in m_lines[6 + len(wfn.symbols) :] for tok in line.split()]
    ).reshape(nx, ny, nz)
    expected = np.where(grid.rho <= cutoff, grid.rdg, nci.RDG_MASK_VALUE)
    assert np.allclose(m_data, expected, rtol=1e-4, atol=1e-5)

    for bad_cutoff in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            nci.write_cube(
                str(tmp_path / "bad_cutoff.cube"),
                wfn,
                grid,
                field="rdg",
                rho_cutoff=bad_cutoff,
            )


def test_isosurface_taubin_smoothing_preserves_volume():
    pytest.importorskip("pyvista")
    from nci_analyzer.wavefunction import BOHR_TO_ANGSTROM

    wfn = load("water_dimer.wfn")
    grid = nci.compute_grid(wfn, spacing=0.22, margin=1.5)
    mesh = nci.isosurface_mesh(grid, isovalue=0.5, rho_cutoff=0.05, smooth=True)
    assert mesh is not None and mesh.n_points > 0
    pts_bohr = np.asarray(mesh.points, dtype=float) / BOHR_TO_ANGSTROM
    _, true_rdg, _ = nci.evaluate_points(wfn, pts_bohr)
    # Volume-preserving Taubin smoothing keeps vertices near the 0.50 isosurface
    # (Laplacian smoothing previously shrank the median RDG down to ~0.40).
    assert 0.45 <= float(np.median(true_rdg)) <= 0.55


def test_numerical_regression_points_and_full_grid():
    """Pinned point-wise and full-3D-grid regression values across four molecules."""
    cases = [
        (
            "water_dimer.wfn",
            [[0.0, 0.0, 0.0], [1.5, 0.2, 0.0]],
            [0.0232900136, 0.3781014003],
            [0.5350578276, 0.5651653420],
            [-0.0232900136, -0.3781014003],
        ),
        (
            "benzene.wfn",
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]],
            [0.0197884722, 0.0098728406],
            [0.0, 0.6372335699],
            [0.0197884722, 0.0098728406],
        ),
        (
            "cubane.wfn",
            [[0.0, 0.0, 0.0], [1.5, 1.5, 0.0]],
            [0.0293997937, 0.2391818004],
            [0.0, 0.0374209674],
            [0.0293997937, -0.2391818004],
        ),
        (
            "gaussian_hi_lanl2dz.wfx",
            [[0.0, 0.0, 2.0], [1.5, 0.0, 0.0]],
            [1.1605573552, 0.0218148230],
            [0.6062562005, 1.1391154375],
            [-1.1605573552, -0.0218148230],
        ),
    ]
    for fname, pts, exp_rho, exp_rdg, exp_sl2 in cases:
        wfn = load(fname)
        rho, rdg, sl2 = nci.evaluate_points(wfn, np.asarray(pts, dtype=float))
        assert np.allclose(rho, exp_rho, rtol=1e-7, atol=1e-9), fname
        assert np.allclose(rdg, exp_rdg, rtol=1e-7, atol=1e-9), fname
        assert np.allclose(sl2, exp_sl2, rtol=1e-7, atol=1e-9), fname

    # Full 3D grid regression on water dimer
    wfn = load("water_dimer.wfn")
    grid = nci.compute_grid(wfn, spacing=0.35, margin=1.5)
    assert grid is not None
    assert grid.shape == (30, 16, 18)
    dv = grid.spacing**3
    assert float(grid.rho.sum() * dv) == pytest.approx(19.15996253, rel=1e-6)
    assert float(grid.sign_lambda2_rho.sum() * dv) == pytest.approx(
        -16.75038270, rel=1e-6
    )
    assert float(grid.rdg.min()) == pytest.approx(0.16818726, rel=1e-6)
    hb_mask = (grid.rdg < 0.5) & (grid.rho < 0.05) & (grid.sign_lambda2_rho < -0.01)
    assert int(np.sum(hb_mask)) == 12

    # Additional full 3D grid regressions: aromatic benzene and ECP+EDF HI
    extra_grids = [
        ("benzene.wfn", 0.45, (29, 26, 8), 36.37555743, -10.47228639, 0.06760107),
        (
            "gaussian_hi_lanl2dz.wfx",
            0.35,
            (10, 10, 19),
            46.47168764,
            -45.54712876,
            0.09553079,
        ),
    ]
    for fname, sp, exp_shape, exp_rho_int, exp_sl2_int, exp_rdg_min in extra_grids:
        g = nci.compute_grid(load(fname), spacing=sp, margin=1.5)
        assert g is not None
        assert g.shape == exp_shape, fname
        dv_g = g.spacing**3
        assert float(g.rho.sum() * dv_g) == pytest.approx(exp_rho_int, rel=1e-6), fname
        assert float(g.sign_lambda2_rho.sum() * dv_g) == pytest.approx(
            exp_sl2_int, rel=1e-6
        ), fname
        assert float(g.rdg.min()) == pytest.approx(exp_rdg_min, rel=1e-6), fname


def test_write_cube_ghost_atoms_and_ecp_charges(tmp_path):
    from nci_analyzer.wavefunction import parse_wfx

    wfx = """<Title>
ghost test
</Title>
<Keywords>
GTO
</Keywords>
<Number of Nuclei>
2
</Number of Nuclei>
<Number of Primitives>
2
</Number of Primitives>
<Number of Occupied Molecular Orbitals>
1
</Number of Occupied Molecular Orbitals>
<Nuclear Names>
H1
C2
</Nuclear Names>
<Atomic Numbers>
1
0
</Atomic Numbers>
<Nuclear Charges>
1.0
0.0
</Nuclear Charges>
<Nuclear Cartesian Coordinates>
0.0 0.0 0.0
0.0 0.0 2.0
</Nuclear Cartesian Coordinates>
<Primitive Centers>
1 2
</Primitive Centers>
<Primitive Types>
1 1
</Primitive Types>
<Primitive Exponents>
0.5 0.5
</Primitive Exponents>
<Molecular Orbital Occupation Numbers>
2.0
</Molecular Orbital Occupation Numbers>
<Molecular Orbital Primitive Coefficients>
<MO Number>
1
</MO Number>
0.7 0.3
</Molecular Orbital Primitive Coefficients>
<Molecular Orbital Spin Types>
Alpha and Beta
</Molecular Orbital Spin Types>
"""
    wfn = parse_wfx(wfx)
    grid = nci.compute_grid(wfn, spacing=1.0, margin=0.5)
    out = tmp_path / "ghost.cube"
    nci.write_cube(str(out), wfn, grid)
    atom_lines = out.read_text(encoding="utf-8").splitlines()[6:8]
    assert int(atom_lines[0].split()[0]) == 1
    assert float(atom_lines[0].split()[1]) == pytest.approx(1.0)
    assert int(atom_lines[1].split()[0]) == 0
    assert float(atom_lines[1].split()[1]) == pytest.approx(0.0)

    # ECP atom with positive effective charge (I: charge=7.0) keeps Z=53.
    ecp_wfn = load("gaussian_hi_lanl2dz.wfx")
    ecp_grid = nci.compute_grid(ecp_wfn, spacing=1.0, margin=0.5)
    ecp_out = tmp_path / "ecp.cube"
    nci.write_cube(str(ecp_out), ecp_wfn, ecp_grid)
    ecp_atoms = [
        (int(line.split()[0]), float(line.split()[1]))
        for line in ecp_out.read_text(encoding="utf-8").splitlines()[
            6 : 6 + len(ecp_wfn.symbols)
        ]
    ]
    assert (53, pytest.approx(7.0)) in ecp_atoms
    assert (1, pytest.approx(1.0)) in ecp_atoms


#: Printed by Multiwfn 3.8(dev), 8 December 2024, for the same files with
#: RDG_maxrho = 0: point (bohr), rho, RDG, sign(lambda2)rho.
MULTIWFN = {
    "caffeine.wfn.gz": [
        ([3.763165, -3.538216, 1.942831], 0.00368535, 2.0083, -0.00368535),
        ([-0.156835, -2.558216, -0.997169], 0.176517, 0.398623, -0.176517),
        ([7.193165, 1.851784, -0.507169], 0.00801936, 1.71208, -0.00801936),
        ([-0.646835, -4.028216, -1.487169], 0.0370006, 1.02359, 0.0370006),
        ([-5.056835, -3.538216, -0.017169], 0.18781, 0.408599, 0.18781),
        ([-7.016835, -0.108216, -0.997169], 0.0851221, 1.01995, -0.0851221),
    ],
    "water_dimer.wfn": [
        ([0.16478, -0.606268, 1.766527], 0.00354292, 1.83759, 0.00354292),
        ([2.95478, 2.493732, 0.216527], 0.0144682, 1.52954, -0.0144682),
        ([-2.31522, 1.563732, -0.713473], 0.0376562, 1.16629, 0.0376562),
        ([3.26478, -2.156268, -0.713473], 0.0132745, 1.62111, -0.0132745),
        ([-0.14522, 1.253732, 0.216527], 0.010023, 1.09198, 0.010023),
        ([1.09478, 0.323732, -0.713473], 0.0806326, 0.975947, -0.0806326),
    ],
    "benzene.wfn": [
        ([0.706676, -0.414538, 2.6], 0.00471347, 1.60615, 0.00471347),
        ([-2.443324, 3.085462, -1.95], 0.0157359, 1.29194, -0.0157359),
        ([4.206676, 1.335462, 1.55], 0.0117419, 1.47049, 0.0117419),
        ([-4.893324, -1.464538, -0.55], 0.01649, 1.49192, -0.01649),
        ([-1.393324, 3.785462, 1.9], 0.0151396, 1.32026, 0.0151396),
        ([-1.043324, -0.414538, -0.9], 0.0609637, 0.738297, 0.0609637),
    ],
    "cubane.wfn": [
        ([0.244148, -1.975852, -4.195852], 0.0047841, 1.82863, 0.0047841),
        ([-1.975852, 4.314148, -2.715852], 0.00906752, 1.80164, -0.00906752),
        ([-3.085852, -2.345852, -0.865852], 0.0429154, 0.867598, 0.0429154),
        ([-4.195852, 2.834148, -2.715852], 0.0131029, 1.63181, -0.0131029),
        ([-4.195852, -2.345852, 0.984148], 0.00625257, 1.81045, 0.00625257),
        ([-2.715852, -2.715852, 3.204148], 0.139214, 0.732124, -0.139214),
    ],
    "h2o_mp2.wfn": [
        ([-2.77, -0.290901, -0.436659], 0.00484408, 1.95986, -0.00484408),
        ([2.75, 0.399099, 0.943341], 0.0050966, 1.9395, -0.0050966),
        ([-0.93, -0.060901, -2.276659], 0.00786028, 1.77514, 0.00786028),
        ([0.91, -1.900901, -0.666659], 0.0415434, 1.15883, -0.0415434),
        ([0.68, 0.399099, -1.586659], 0.0432873, 1.10319, 0.0432873),
        ([-0.7, 0.169099, -0.896659], 0.174775, 0.700234, -0.174775),
    ],
    "gaussian_hi_lanl2dz.wfx": [
        ([-1.9, -3.0, 1.4], 0.00320601, 1.91065, -0.00320601),
        ([-0.36, -0.58, 5.58], 0.024009, 1.14801, -0.024009),
        ([-1.24, -1.24, 1.18], 0.0353706, 0.815009, 0.0353706),
        ([2.94, 1.18, 2.06], 0.00971422, 1.36654, -0.00971422),
        ([-1.68, 1.18, 0.74], 0.0149999, 1.14638, 0.0149999),
        ([1.4, 1.4, 3.16], 0.102566, 0.515354, -0.102566),
    ],
}


@pytest.mark.parametrize("name", MULTIWFN)
def test_values_printed_by_multiwfn(name):
    points, rho, rdg, sl2 = zip(*MULTIWFN[name])
    result = nci.evaluate_points(load(name), np.array(points))
    for ours, printed in zip(result, (rho, rdg, sl2)):
        # Six significant digits are printed.
        np.testing.assert_allclose(ours, printed, rtol=6e-6)


@pytest.mark.parametrize(
    "name, symbol", [("pbme4_lanl2dz.wfn", "Pb"), ("gamess_bih3_sbkjc.wfn", "Bi")]
)
def test_no_shell_around_an_atom_without_its_core(name, symbol):
    """A bare valence shell (4 electrons of Pb, 5 of Bi) is no interaction."""
    wfn = load(name)
    index = wfn.symbols.index(symbol)
    assert wfn.missing_cores() == [index]
    grid = nci.compute_grid(wfn, spacing=0.25, margin=2.0)
    raw = (grid.rdg < 0.5) & (grid.rho <= 0.05)
    assert raw.sum() > 1000
    assert nci.isosurface_mesh(grid, isovalue=0.5, rho_cutoff=0.05) is None
    assert not (nci.scatter_data(grid, rho_cutoff=0.05)[1] < 0.5).any()
    ((center, limits),) = grid.core_regions
    assert np.allclose(center, wfn.coords[index])
    assert 2.6 < limits.max() < 2.9


def test_masked_cube_leaves_out_missing_cores_and_raw_cube_keeps_them(tmp_path):
    wfn = load("gamess_bih3_sbkjc.wfn")
    grid = nci.compute_grid(wfn, spacing=0.4, margin=1.0)

    def low_values(name, cutoff):
        path = tmp_path / name
        nci.write_cube(str(path), wfn, grid, field="rdg", rho_cutoff=cutoff)
        lines = path.read_text(encoding="utf-8").splitlines()[6 + len(wfn.symbols) :]
        return (np.array(" ".join(lines).split(), dtype=float) < 0.5).sum()

    assert low_values("masked.cube", 0.05) == 0
    assert low_values("raw.cube", None) == (grid.rdg < 0.5).sum() > 0


@pytest.mark.parametrize("name", ["ch3i_nh3_lanl2dz.wfn", "i2_pyridine_lanl2dz.wfn"])
def test_halogen_bond_of_an_atom_without_its_core_stays(name):
    """The N...I surface begins 2.7 (CH3I...NH3) and 2.3 bohr (I2-pyridine) from I."""
    wfn = load(name)
    nitrogen = wfn.coords[wfn.symbols.index("N")]
    iodine = min(
        (wfn.coords[i] for i in wfn.missing_cores()),
        key=lambda place: np.linalg.norm(place - nitrogen),
    )
    grid = nci.compute_grid(wfn, spacing=0.25, margin=1.0)
    low = nci.masked_rdg(grid, 0.05) < 0.5
    raw = (grid.rdg < 0.5) & (grid.rho <= 0.05)
    axis = (nitrogen - iodine) / np.linalg.norm(nitrogen - iodine)
    points = np.stack(np.indices(grid.shape), axis=-1) * grid.spacing + grid.origin
    along = (points - iodine) @ axis
    apart = np.linalg.norm(points - iodine - along[..., None] * axis, axis=-1)
    contact = (along > 2.2) & (along < 3.5) & (apart < 1.5)
    assert (raw & contact).sum() > 20
    assert (low & contact).sum() == (raw & contact).sum()


def test_complete_densities_have_no_core_regions():
    for name in ("water_dimer.wfn", "gaussian_hi_lanl2dz.wfx"):
        assert nci.missing_core_regions(load(name)) == ()


def test_missing_orbitals_are_noticed():
    """orca_2aim leaves out the weakly occupied orbitals of a CASSCF singlet."""
    for name in ("water_dimer.wfn", "h2o_mp2.wfn", "gaussian_hi_lanl2dz.wfx"):
        assert nci.missing_electrons_note(load(name)) == "", name
    wfn = load("h2o_631gd.wfn")
    wfn.occupations[-1] = 1.47
    assert "9.47 electrons, not a whole number" in nci.missing_electrons_note(wfn)
    # A .wfx file states the number, so a missing whole pair is noticed too.
    wfn.alpha_electrons = wfn.beta_electrons = 5.0
    wfn.occupations[-1] = 0.0
    assert "8.00 electrons, but the file states 10" in nci.missing_electrons_note(wfn)
    assert nci.validate_wavefunction(wfn) is wfn


def test_default_colormap_keeps_weak_interactions_green():
    """The default is the blue-green-red scale of the literature, not a rainbow."""
    pytest.importorskip("matplotlib")
    assert settings.DEFAULTS["colormap"] == "bgr"
    cmap = settings.colormap("bgr")
    assert cmap(0.0)[:3] == (0.0, 0.0, 1.0)
    assert cmap(1.0)[:3] == (1.0, 0.0, 0.0)
    lo, hi = settings.DEFAULTS["color_min"], settings.DEFAULTS["color_max"]
    assert (lo, hi) == (-0.035, 0.020)
    for value in (-0.005, 0.0, 0.005):
        red, green, blue = cmap((value - lo) / (hi - lo))[:3]
        assert green > red and green > blue


def test_every_colormap_choice_is_usable():
    matplotlib = pytest.importorskip("matplotlib")
    for name in settings.COLORMAPS:
        cmap = settings.colormap(name)
        if isinstance(cmap, str):
            cmap = matplotlib.colormaps[cmap]
        assert len(cmap(0.5)) == 4


def test_saved_jet_setting_is_kept():
    assert settings.sanitize({"colormap": "jet"})["colormap"] == "jet"
