"""Headless GUI and host-integration tests for the NCI Analyzer plugin."""

import json
import os
from unittest.mock import MagicMock

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("rdkit")
pv = pytest.importorskip("pyvista")

from rdkit import Chem

import nci_analyzer as plugin

FOLDER = os.path.join(os.path.dirname(__file__), "sample_outputs")


@pytest.fixture(scope="session")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


class FakePlotter:
    def __init__(self):
        self.actors = {}

    def add_mesh(self, mesh, name, **_kwargs):
        assert mesh.n_points > 0
        self.actors[name] = mesh
        return MagicMock()

    def remove_actor(self, name, render=True):
        self.actors.pop(name, None)

    def render(self):
        pass


class FakeContext:
    def __init__(self):
        self.plotter = FakePlotter()
        self._current_molecule = None
        self.draw_calls = 0
        self.windows, self.menus, self.resets = {}, {}, []
        self.project, self.messages, self.modified = None, [], 0

    @property
    def current_molecule(self):
        return self._current_molecule

    @current_molecule.setter
    def current_molecule(self, mol):
        self._current_molecule = mol
        if mol is not None:
            self.draw_molecule_3d(mol)

    def register_document_reset_handler(self, callback):
        self.resets.append(callback)

    def register_save_handler(self, callback):
        self.save = callback

    def register_load_handler(self, callback):
        self.load = callback

    def get_current_file(self):
        return self.project

    def show_status_message(self, message, timeout=3000):
        self.messages.append(message)

    def mark_project_modified(self):
        self.modified += 1

    def add_menu_action(self, path, callback):
        self.menus[path] = callback

    def get_window(self, key):
        return self.windows.get(key)

    def register_window(self, key, window):
        self.windows[key] = window

    def get_main_window(self):
        return None

    def draw_molecule_3d(self, mol):
        self.draw_calls += 1
        self.plotter.actors.clear()
        self.plotter.actors["atoms"] = pv.Actor()

    def enter_3d_viewer_mode(self):
        pass

    def reset_3d_camera(self):
        pass


@pytest.fixture(autouse=True)
def _isolate_settings(tmp_path, monkeypatch):
    """Keep GUI tests from reading or mutating nci_analyzer/settings.json."""
    from nci_analyzer import settings

    monkeypatch.setattr(settings, "SETTINGS_FILE", str(tmp_path / "settings.json"))


@pytest.fixture(autouse=True)
def _no_dialog_waits(monkeypatch):
    """An unexpected error box must fail the test, not wait for a click."""

    def unexpected(*args, **_kwargs):
        raise AssertionError(f"unexpected dialog: {args[1:]}")

    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", unexpected)


@pytest.fixture
def context(qapp):
    ctx = FakeContext()
    plugin.initialize(ctx)
    yield ctx
    for reset in ctx.resets:
        reset()


WATER = os.path.join(FOLDER, "h2o_631gd.wfn")
MENU = "Analysis/Wavefunction/NCI Analyzer..."


def _window_with_grid(context, qapp, path, surface=True):
    """Open *path* in the window and calculate a coarse grid."""
    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    if window.path != str(path):
        assert window.load_file(str(path))
    window.iso_spin.setValue(0.9)
    window.cutoff_spin.setValue(0.4)
    window.spacing_spin.setValue(0.3)
    window.margin_spin.setValue(1.5)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert ("nci_surface" in context.plotter.actors) or not surface
    return window


def test_open_calculate_scatter_and_project_roundtrip(context, qapp, tmp_path):
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    assert context.draw_calls == 1

    window.spacing_spin.setValue(0.22)
    window.margin_spin.setValue(1.5)
    window.start_calculation()
    assert window._worker is not None
    assert window._worker.wait(30000)
    qapp.processEvents()

    assert window.grid is not None
    assert "nci_surface" in context.plotter.actors
    assert context.modified == 3  # spacing, margin, result

    # Toggling show_surface hides and restores the 3D isosurface
    window.show_check.setChecked(False)
    assert "nci_surface" not in context.plotter.actors
    window.show_check.setChecked(True)
    assert "nci_surface" in context.plotter.actors

    # 2D scatter window opens and renders without error
    window.open_scatter()
    assert window._scatter is not None and window._scatter.isVisible()

    # Project save/restore
    state = context.save()
    assert state["wfn"].endswith("water_dimer.wfn")
    assert state["options"]["grid_spacing"] == pytest.approx(0.22)

    # Host swap clears results
    context.current_molecule = Chem.MolFromSmiles("C")
    window.follow_host()
    assert window.grid is None and "nci_surface" not in context.plotter.actors
    assert not window.cube_button.isEnabled()
    window.close()


def test_color_and_scatter_range_invariants(context, qapp, tmp_path):
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))
    window.spacing_spin.setValue(0.45)
    window.margin_spin.setValue(1.0)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()

    # Raising cmin past cmax auto-adjusts cmax so cmin < cmax holds
    window.cmin_spin.setValue(0.050)
    assert window.cmin_spin.value() < window.cmax_spin.value()
    assert window.settings["color_min"] == pytest.approx(window.cmin_spin.value())
    assert window.settings["color_max"] == pytest.approx(window.cmax_spin.value())

    # Boundary: setting cmin to upper bound clamps cmin below max
    window.cmin_spin.setValue(0.500)
    assert window.cmin_spin.value() < window.cmax_spin.value()

    # Boundary: setting cmax to lower bound clamps cmax above min
    window.cmax_spin.setValue(-0.500)
    assert window.cmin_spin.value() < window.cmax_spin.value()

    # Scatter range invariant & no unnecessary 3D draw on scatter axis change
    window.open_scatter()
    draw_count = 0
    orig_draw = window.draw

    def counting_draw():
        nonlocal draw_count
        draw_count += 1
        orig_draw()

    window.draw = counting_draw
    window._scatter.x_min.setValue(0.100)
    assert window._scatter.x_min.value() < window._scatter.x_max.value()
    assert draw_count == 0
    window.close()


def _counted_draws(window):
    """Count the calls of window.draw() from now on."""
    calls, draw = [], window.draw

    def counting():
        calls.append(1)
        draw()

    window.draw = counting
    return calls


def test_only_the_own_surface_causes_a_redraw(context, qapp):
    """Two analyzers in one view must not take each other's actors for a redraw."""
    window = _window_with_grid(context, qapp, WATER)
    actors = context.plotter.actors
    draws = _counted_draws(window)

    # A colour bar, and an analyzer that draws its surface again and again
    context.plotter.scalar_bars = {"sign_lambda2_rho": object()}
    actors["vtkScalarBarActor(Addr=1234)"] = object()
    for _ in range(3):
        actors["fukui_surface"] = object()
        window.follow_host()
    assert not draws

    context.draw_molecule_3d(context.current_molecule)  # the host clears the view
    window.follow_host()
    assert len(draws) == 1 and "nci_surface" in actors

    actors["nci_surface"] = object()  # replaced
    window.follow_host()
    assert len(draws) == 2

    # An empty surface is not drawn again either.
    window.iso_spin.setValue(0.05)
    assert "nci_surface" not in actors
    del draws[:]
    window.follow_host()
    assert not draws
    window.close()


def test_restore_syncs_colormap_and_color_range(context, qapp, tmp_path):
    wfn_path = os.path.join(FOLDER, "h2o_631gd.wfn")

    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    window.load_file(wfn_path)

    window.restore(
        wfn_path,
        {
            "grid_spacing": 0.45,
            "grid_margin": 1.0,
            "color_min": -0.050,
            "color_max": 0.040,
            "colormap": "coolwarm",
        },
    )
    assert window.cmin_spin.value() == pytest.approx(-0.050)
    assert window.cmax_spin.value() == pytest.approx(0.040)
    assert window.cmap_choice.currentData() == "coolwarm"
    # No disk cache: restore loads the file but does not resurrect a grid.
    assert window.grid is None
    assert not window.cube_button.isEnabled()
    window.close()


def test_stale_worker_signals_ignored_after_stop(context, qapp, tmp_path):
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))
    window.status.setText("Idle")

    # Simulate stale signal arriving when no worker is active
    window._on_progress("Stale", 0.5)
    assert window.status.text() == "Idle"
    window._on_finished(MagicMock())
    assert window.grid is None
    window.close()


def test_in_memory_reuse_cube_export_and_save_image_error(
    context, qapp, tmp_path, monkeypatch
):
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))

    window.spacing_spin.setValue(0.45)
    window.margin_spin.setValue(1.0)
    window.start_calculation()
    assert window._worker is not None
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert "(in memory)" not in window.status.text()

    # Second run with identical settings reuses the in-memory grid.
    grid = window.grid
    window.start_calculation()
    assert window._worker is None
    assert window.grid is grid
    assert "(in memory)" in window.status.text()

    # Export Gaussian .cube via GUI
    cube_out = tmp_path / "exported_rdg.cube"
    monkeypatch.setattr(
        QtWidgets.QInputDialog,
        "getItem",
        staticmethod(lambda *args, **kwargs: ("RDG (rdg)", True)),
    )
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(cube_out), "")),
    )
    window.export_cube()
    assert cube_out.is_file() and cube_out.stat().st_size > 0

    # Unsupported image format in ScatterWindow.save_image shows QMessageBox.critical
    window.open_scatter()
    errors = []
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(tmp_path / "bad.unknownext"), "")),
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "critical",
        staticmethod(lambda *args, **kwargs: errors.append(args)),
    )
    window._scatter.save_image()
    assert len(errors) == 1
    window.close()


def test_external_file_change_reloads_instead_of_reusing_grid(context, qapp, tmp_path):
    import shutil

    path = tmp_path / "h2o.wfn"
    shutil.copy(os.path.join(FOLDER, "h2o_631gd.wfn"), path)

    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(str(path))
    window.spacing_spin.setValue(0.45)
    window.margin_spin.setValue(1.0)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    grid = window.grid
    assert grid is not None

    # Unchanged file: identical settings reuse the in-memory grid.
    window.start_calculation()
    assert window._worker is None
    assert window.grid is grid
    assert "(in memory)" in window.status.text()

    # External rewrite (size and mtime change): Calculate must reload the
    # file and recompute, not hand back the stale grid.
    with open(path, "ab") as handle:
        handle.write(b"\n")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    window.start_calculation()
    assert window._worker is not None
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert window.grid is not None and window.grid is not grid
    assert "(in memory)" not in window.status.text()

    # And the reloaded file reuses again while it stays unchanged.
    grid = window.grid
    window.start_calculation()
    assert window._worker is None
    assert window.grid is grid
    window.close()


def test_draw_failure_shows_status_instead_of_propagating(context, qapp, monkeypatch):
    from nci_analyzer import gui as gui_module

    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))
    window.grid = object()

    def raise_memory(*args, **kwargs):
        raise MemoryError("out of memory building isosurface")

    monkeypatch.setattr(gui_module.nci, "isosurface_mesh", raise_memory)
    window.draw()  # must not raise
    assert "Could not draw isosurface" in window.status.text()
    assert "out of memory" in window.status.text()
    window.grid = None
    window.close()


def test_external_change_reload_failure_clears_stale_results(
    context, qapp, tmp_path, monkeypatch
):
    import shutil

    path = tmp_path / "h2o.wfn"
    shutil.copy(os.path.join(FOLDER, "h2o_631gd.wfn"), path)

    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(str(path))
    window.spacing_spin.setValue(0.45)
    window.margin_spin.setValue(1.0)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert window.grid is not None
    assert window.scatter_button.isEnabled()
    assert window.cube_button.isEnabled()

    # External rewrite corrupts the file: reload fails, and the old grid
    # must not remain exportable as if it matched the file on disk.
    errors = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "critical",
        staticmethod(lambda *args, **kwargs: errors.append(args)),
    )
    path.write_bytes(b"not a wavefunction\n")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    window.start_calculation()
    assert errors
    assert window._worker is None
    assert window.grid is None
    assert not window.scatter_button.isEnabled()
    assert not window.cube_button.isEnabled()
    assert "previous NCI results cleared" in window.status.text()
    window.close()


def test_build_molecule_maps_deuterium_and_tritium_to_hydrogen():
    from nci_analyzer import gui as gui_module
    from nci_analyzer.wavefunction import Wavefunction

    wfn = Wavefunction(
        ["D", "T", "O"],
        [[0.0, 0.0, 0.0], [0.0, 1.4, 0.0], [1.4, 0.0, 0.0]],
        [1.0, 1.0, 8.0],
        [0],
        [1],
        [0.5],
        [[1.0]],
        [2.0],
    )
    mol = gui_module.build_molecule(wfn)
    assert [a.GetAtomicNum() for a in mol.GetAtoms()] == [1, 1, 8]
    assert [a.GetIsotope() for a in mol.GetAtoms()] == [2, 3, 0]


def test_file_label_shows_edf_electrons_and_missing_core_warning(context, qapp):
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]

    # ECP + EDF fixture reports total electrons (including core) and core count.
    assert window.load_file(os.path.join(FOLDER, "gaussian_hi_lanl2dz.wfx"))
    assert "54 electrons (46 core)" in window.file_label.text()
    assert "missing ECP core" not in window.file_label.text()

    # Without EDF core density, missing_cores() warning is surfaced.
    from nci_analyzer.wavefunction import read_wfn

    wfn_no_edf = read_wfn(os.path.join(FOLDER, "gaussian_hi_lanl2dz.wfx"))
    import numpy as np

    wfn_no_edf.core_centers = np.zeros(0, dtype=int)
    wfn_no_edf.core_exponents = np.zeros(0)
    wfn_no_edf.core_coefficients = np.zeros(0)
    assert wfn_no_edf.missing_cores()

    from unittest.mock import patch

    with patch("nci_analyzer.gui.read_wfn", return_value=wfn_no_edf):
        assert window.load_file(os.path.join(FOLDER, "gaussian_hi_lanl2dz.wfx"))
    assert "missing ECP core" in window.file_label.text()
    assert "Warning: missing ECP core density" in window.status.text()
    window.close()


def test_follow_host_clears_path_for_autoload_and_reject_cleans_up(context, qapp):
    wfn_path = os.path.join(FOLDER, "water_dimer.wfn")
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(wfn_path)

    # Host switches molecule: follow_host must clear path so reopen auto-loads.
    context.current_molecule = Chem.MolFromSmiles("C")
    window.follow_host()
    assert window.path is None
    assert window.file_label.text() == "No file opened."

    # Reopening via menu with host pointing at a .wfn auto-loads it again.
    context.project = wfn_path
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    assert window.path == wfn_path

    # Calculate and verify reject() (Escape key) triggers closeEvent cleanup.
    window.spacing_spin.setValue(0.35)
    window.margin_spin.setValue(1.5)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert "nci_surface" in context.plotter.actors

    window.reject()
    assert not window.isVisible()
    assert "nci_surface" not in context.plotter.actors


def test_scatter_respects_rho_cutoff_and_default_export_paths(
    context, qapp, tmp_path, monkeypatch
):
    wfn_path = os.path.join(FOLDER, "water_dimer.wfn")
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(wfn_path)
    window.spacing_spin.setValue(0.35)
    window.margin_spin.setValue(1.5)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()

    # Tighten rho_cutoff so fewer points remain than unmasked scatter_x_range.
    window.open_scatter()
    window._scatter.x_min.setValue(-0.10)
    window._scatter.x_max.setValue(0.10)
    window.cutoff_spin.setValue(0.020)
    qapp.processEvents()
    assert window._scatter.options["rho_cutoff"] == pytest.approx(0.020)

    # Export CSV and verify both default save path and rho_cutoff filtering.
    csv_out = tmp_path / "scatter.csv"
    seen_defaults = []

    def fake_save(_parent, _title, default_path, _filt):
        seen_defaults.append(default_path)
        if default_path.endswith(".csv"):
            return str(csv_out), ""
        return "", ""

    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName", staticmethod(fake_save)
    )
    window._scatter.export_csv()
    window._scatter.save_image()

    assert seen_defaults[0] == os.path.join(
        os.path.dirname(wfn_path), "water_dimer_scatter.csv"
    )
    assert seen_defaults[1] == os.path.join(
        os.path.dirname(wfn_path), "water_dimer_scatter.png"
    )
    rows = [
        line.split(",")
        for line in csv_out.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#") and not line.startswith("sign_")
    ]
    assert rows
    assert all(abs(float(r[0])) <= 0.020 + 1e-8 for r in rows)
    window.close()


def test_stop_worker_race_when_finished_after_wait_timeout(context, qapp):
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]

    fake_worker = MagicMock()
    fake_worker.wait.return_value = False
    fake_worker.isRunning.return_value = False
    window._worker = fake_worker

    window._stop_worker()
    assert window._worker is None
    assert fake_worker not in window._abandoned_workers
    fake_worker.deleteLater.assert_called()
    window.close()


def test_state_for_project_empty_when_dialog_closed(context, qapp):
    wfn_path = os.path.join(FOLDER, "h2o_631gd.wfn")
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(wfn_path)
    assert context.save()["wfn"] == wfn_path

    # Closing the dialog must not leave zombie project state behind.
    window.close()
    assert not window.isVisible()
    assert window.state_for_project() == {}
    assert context.save() == {}


def test_restore_and_reopen_skip_when_workspace_empty(context, qapp):
    wfn_path = os.path.join(FOLDER, "h2o_631gd.wfn")
    assert context.current_molecule is None

    # load_state / reopen must return early without opening the dialog or loading.
    context.load({"wfn": wfn_path, "options": {"grid_spacing": 0.30}})
    qapp.processEvents()
    assert plugin.WINDOW_ID not in context.windows
    assert context.current_molecule is None

    # Direct restore() with no host molecule returns False and skips load_file().
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.restore(wfn_path, {"grid_spacing": 0.30}) is False
    assert window.wfn is None
    assert context.current_molecule is None
    window.close()


def test_clear_overlay_tolerates_torndown_plotter(context, qapp):
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]

    class TornDownPlotter:
        def __init__(self):
            self.actors = {}

        def remove_actor(self, name, render=True):
            raise RuntimeError("plotter already destroyed")

        def render(self):
            raise RuntimeError("plotter already destroyed")

    context.plotter = TornDownPlotter()
    window.clear_overlay()  # must not raise
    window.close()


def test_host_knows_that_bond_orders_are_unknown(context, monkeypatch):
    """Bonds come from the distances: the host must not offer to optimize them."""
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    host = MagicMock(is_xyz_derived=False)
    monkeypatch.setattr(context, "get_main_window", lambda: host)
    window.load_file(os.path.join(FOLDER, "benzene.wfn"))
    assert host.is_xyz_derived is True
    mol = context.current_molecule
    assert mol.GetIntProp("_xyz_skip_checks") == 1
    assert sum(atom.GetTotalNumHs() for atom in mol.GetAtoms()) == 0
    assert mol.GetRingInfo().NumRings() == 1


def test_build_molecule_ghost_atoms_unbonded_and_ecp_preserved():
    from nci_analyzer import gui as gui_module
    from nci_analyzer.wavefunction import Wavefunction, read_wfn

    # Single real H + nearby BSSE ghost C (charge 0.0) -> Z=[1, 0], 0 bonds.
    ghost_pair = Wavefunction(
        ["H", "C"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
        [1.0, 0.0],
        [0, 1],
        [1, 1],
        [0.5, 0.5],
        [[0.7, 0.3]],
        [2.0],
    )
    mol_pair = gui_module.build_molecule(ghost_pair)
    assert [a.GetAtomicNum() for a in mol_pair.GetAtoms()] == [1, 0]
    assert mol_pair.GetNumBonds() == 0

    # Real H-H with a very close ghost C: H-H remains bonded, ghost stays unbonded.
    hh_ghost = Wavefunction(
        ["H", "H", "C"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4], [0.0, 0.0, 2.5]],
        [1.0, 1.0, 0.0],
        [0, 1],
        [1, 1],
        [0.5, 0.5],
        [[0.7, 0.7]],
        [2.0],
    )
    mol_hh = gui_module.build_molecule(hh_ghost)
    assert [a.GetAtomicNum() for a in mol_hh.GetAtoms()] == [1, 1, 0]
    bonds = [
        tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
        for b in mol_hh.GetBonds()
    ]
    assert bonds == [(0, 1)]

    # ECP atom (I, charge 7.0) keeps its atomic number Z=53 and its H-I bond.
    ecp_wfn = read_wfn(os.path.join(FOLDER, "gaussian_hi_lanl2dz.wfx"))
    mol_ecp = gui_module.build_molecule(ecp_wfn)
    assert sorted(a.GetAtomicNum() for a in mol_ecp.GetAtoms()) == [1, 53]
    assert mol_ecp.GetNumBonds() == 1


def test_export_cube_and_csv_survive_reentrant_follow_host(
    context, qapp, tmp_path, monkeypatch
):
    wfn_path = os.path.join(FOLDER, "h2o_631gd.wfn")
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]

    def calc():
        assert window.load_file(wfn_path)
        window.spacing_spin.setValue(0.45)
        window.margin_spin.setValue(1.0)
        window.start_calculation()
        assert window._worker.wait(30000)
        qapp.processEvents()
        assert window.grid is not None

    # Case 1: follow_host() fires during QInputDialog in export_cube().
    calc()
    file_dialog_called = []

    def input_with_reentry(*args, **kwargs):
        context.current_molecule = Chem.MolFromSmiles("C")
        window.follow_host()
        return ("RDG (rdg)", True)

    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getItem", staticmethod(input_with_reentry)
    )
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *a, **kw: (file_dialog_called.append(True), ("", ""))[1]),
    )
    window.export_cube()
    assert not file_dialog_called
    assert window.grid is None

    # Case 2: follow_host() fires during QFileDialog in export_cube().
    calc()
    cube_out = tmp_path / "reentrant.cube"
    monkeypatch.setattr(
        QtWidgets.QInputDialog,
        "getItem",
        staticmethod(lambda *args, **kwargs: ("RDG (rdg)", True)),
    )

    def save_cube_with_reentry(*args, **kwargs):
        context.current_molecule = Chem.MolFromSmiles("C")
        window.follow_host()
        return (str(cube_out), "")

    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName", staticmethod(save_cube_with_reentry)
    )
    window.export_cube()
    assert not cube_out.exists()
    assert "cleared" in window.status.text()

    # Case 3: follow_host() fires during QFileDialog in ScatterWindow.export_csv().
    calc()
    window.open_scatter()
    csv_out = tmp_path / "reentrant.csv"

    def save_csv_with_reentry(*args, **kwargs):
        context.current_molecule = Chem.MolFromSmiles("C")
        window.follow_host()
        return (str(csv_out), "")

    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName", staticmethod(save_csv_with_reentry)
    )
    window._scatter.export_csv()
    assert not csv_out.exists()
    window.close()


def test_restore_validation_before_mutation_and_show_check_sync(context, qapp):
    h2o_path = os.path.join(FOLDER, "h2o_631gd.wfn")
    dimer_path = os.path.join(FOLDER, "water_dimer.wfn")
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]

    # Case 1: expected is None -> settings and widgets stay untouched.
    orig_settings = dict(window.settings)
    orig_spacing = window.spacing_spin.value()
    orig_show = window.show_check.isChecked()
    assert (
        window.restore(h2o_path, {"grid_spacing": 0.42, "show_surface": False}) is False
    )
    assert window.settings == orig_settings
    assert window.spacing_spin.value() == pytest.approx(orig_spacing)
    assert window.show_check.isChecked() is orig_show

    # Case 2: mismatched host molecule -> settings and widgets stay untouched.
    assert window.load_file(dimer_path)
    orig_settings = dict(window.settings)
    orig_cmap = window.cmap_choice.currentData()
    orig_iso = window.iso_spin.value()
    orig_show = window.show_check.isChecked()
    assert (
        window.restore(
            h2o_path,
            {"colormap": "seismic", "isovalue": 1.25, "show_surface": False},
        )
        is False
    )
    assert window.settings == orig_settings
    assert window.cmap_choice.currentData() == orig_cmap
    assert window.iso_spin.value() == pytest.approx(orig_iso)
    assert window.show_check.isChecked() is orig_show

    # Case 3: valid restore updates show_check and ignores non-finite values.
    assert window.restore(
        dimer_path,
        {
            "show_surface": False,
            "isovalue": 0.75,
            "grid_spacing": float("nan"),
        },
    )
    assert window.settings["show_surface"] is False
    assert window.show_check.isChecked() is False
    assert window.iso_spin.value() == pytest.approx(0.75)
    assert window.spacing_spin.value() == pytest.approx(orig_spacing)
    window.close()


def test_grid_worker_uses_python_event_for_cancellation(qapp, monkeypatch):
    from nci_analyzer import gui as gui_module
    from nci_analyzer.wavefunction import read_wfn

    wfn = read_wfn(os.path.join(FOLDER, "h2o_631gd.wfn"))
    worker = gui_module._GridWorker(wfn, 0.5, 1.0)
    captured = {}

    def fake_compute_grid(*args, **kwargs):
        captured["cancelled"] = kwargs.get("cancelled")

    monkeypatch.setattr(gui_module.nci, "compute_grid", fake_compute_grid)
    worker.run()
    cb = captured["cancelled"]
    assert cb is not None
    assert cb == worker._cancel.is_set
    assert not cb()
    worker.requestInterruption()
    assert cb()


def test_cancel_updates_status_and_names_the_results_still_shown(context, qapp):
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))

    window.spacing_spin.setValue(0.10)
    window.start_calculation()
    window.cancel_button.click()
    qapp.processEvents()
    assert window._worker is None
    assert window.status.text() == "Calculation cancelled."

    window.spacing_spin.setValue(0.50)
    window.margin_spin.setValue(1.0)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    grid = window.grid
    assert grid is not None

    # An earlier grid stays on display, so the message must say which one.
    window.spacing_spin.setValue(0.10)
    window.start_calculation()
    window.cancel_button.click()
    qapp.processEvents()
    assert window.grid is grid
    assert "cancelled" in window.status.text()
    assert "spacing 0.50 bohr" in window.status.text()
    window.close()


def test_reload_of_rewritten_file_keeps_document_with_same_geometry(
    context, qapp, tmp_path
):
    import shutil

    path = tmp_path / "mol.wfn"
    shutil.copy(os.path.join(FOLDER, "h2o_631gd.wfn"), path)
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    host = MagicMock()
    context.get_main_window = lambda: host
    assert window.load_file(str(path))
    clear_all = host.edit_actions_manager.clear_all
    clear_all.reset_mock()
    window.spacing_spin.setValue(0.45)
    window.margin_spin.setValue(1.0)
    shown = context.current_molecule

    # Same nuclei, new file: the open document stays as it is.
    os.utime(path, ns=(1, 1))
    old_wfn = window.wfn
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert window.wfn is not old_wfn
    assert window.grid is not None
    clear_all.assert_not_called()
    assert context.current_molecule is shown

    # Other nuclei: the file is opened as a new document.
    shutil.copy(os.path.join(FOLDER, "water_dimer.wfn"), path)
    os.utime(path, ns=(2, 2))
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    clear_all.assert_called_once()
    assert context.current_molecule.GetNumAtoms() == 6
    window.close()


def test_menu_loads_another_file_of_the_host_with_the_same_nuclei(
    context, qapp, tmp_path
):
    import shutil

    neutral, anion = tmp_path / "neutral.wfn", tmp_path / "anion.wfn"
    shutil.copy(WATER, neutral)
    shutil.copy(WATER, anion)
    window = _window_with_grid(context, qapp, neutral)

    # Saving as a project does not change the wavefunction: the surface stays.
    context.project = str(tmp_path / "water.pmeprj")
    window.follow_host()
    assert "nci_surface" in context.plotter.actors
    assert context.save()["wfn"] == str(neutral)

    context.project = str(anion)
    window.follow_host()
    assert "nci_surface" not in context.plotter.actors
    assert "neutral.wfn" in window.status.text() and "anion.wfn" in window.status.text()
    assert window.grid is not None
    assert context.save() == {}
    window.start_calculation()  # not with the old file
    assert window._worker is None

    molecule = context.current_molecule
    context.menus[MENU]()
    assert context.windows[plugin.WINDOW_ID] is window
    assert window.path == str(anion) and window.grid is None
    assert context.current_molecule is molecule  # the document stays
    window.close()


class FakeHost:
    """The parts of the main window that keep the undo history."""

    def __init__(self, context):
        self.context = context
        self.edit_actions_manager = self.state_manager = self
        self.undo_stack, self.redo_stack = [None], []
        self.has_unsaved_changes = False
        self.titles = 0

    def check_unsaved_changes(self):
        return True

    def clear_all(self, skip_check=False):
        self.context.current_molecule = None
        self.reset_history()
        self.has_unsaved_changes = False

    def reset_history(self):
        self.undo_stack, self.redo_stack = [self.context.current_molecule], []
        self.has_unsaved_changes = True  # as the push of the first state does

    def set_has_unsaved_changes(self, value):
        self.has_unsaved_changes = value

    def update_window_title(self):
        self.titles += 1


def test_first_undo_state_is_the_loaded_molecule(context, qapp, monkeypatch):
    from nci_analyzer.gui import NciDialog

    host = FakeHost(context)
    monkeypatch.setattr(context, "get_main_window", lambda: host)
    window = NciDialog(context)
    assert window.load_file(WATER)
    assert host.undo_stack == [context.current_molecule] != [None]
    assert not host.has_unsaved_changes and host.titles

    # The file of the host itself: only if there are no steps to lose.
    host.undo_stack = [None]
    host.has_unsaved_changes = True
    assert window.load_file(WATER, reload=True)
    assert host.undo_stack == [context.current_molecule]
    assert host.has_unsaved_changes
    host.undo_stack = ["first", "second"]
    assert window.load_file(WATER, reload=True)
    assert host.undo_stack == ["first", "second"]

    # A project brings its own history.
    host.undo_stack = ["project"]
    assert window.restore(WATER, {})
    assert host.undo_stack == ["project"]
    window.close()


def test_calculation_does_not_need_the_file_again(context, qapp, tmp_path):
    import shutil

    path = tmp_path / "water.wfn"
    shutil.copy(WATER, path)
    window = _window_with_grid(context, qapp, path)
    path.rename(tmp_path / "renamed.wfn")
    window.spacing_spin.setValue(0.35)
    window.start_calculation()
    assert window._worker is not None and window._worker.wait(30000)
    qapp.processEvents()
    assert window.grid.spacing == pytest.approx(0.35)
    window.close()


def test_moved_atoms_hide_the_surface_until_undo(context, qapp):
    window = _window_with_grid(context, qapp, WATER)
    original, grid = context.current_molecule, window.grid
    moved = Chem.Mol(original)
    moved.GetConformer().SetAtomPosition(1, (5.0, 5.0, 5.0))
    context.current_molecule = moved
    window.follow_host()
    assert "nci_surface" not in context.plotter.actors
    assert window.grid is grid and "Undo" in window.status.text()

    context.current_molecule = original
    window.follow_host()
    assert "nci_surface" in context.plotter.actors
    assert window.status.text().startswith("Done")
    window.close()


def test_project_entry_survives_a_missing_file(context, qapp, tmp_path):
    from nci_analyzer.gui import build_molecule
    from nci_analyzer.wavefunction import read_wfn

    context.current_molecule = build_molecule(read_wfn(WATER))
    context.project = str(tmp_path / "copy.pmeprj")
    state = {"wfn": str(tmp_path / "gone" / "water.wfn"), "options": {"isovalue": 0.7}}
    context.load(state)
    qapp.processEvents()
    assert "not found" in context.messages[-1]
    assert context.save() == state

    # Another molecule does not get the entry.
    context.current_molecule = Chem.MolFromSmiles("C")
    assert context.save() == {}


def test_copied_project_reads_the_file_beside_it(context, qapp, tmp_path):
    import shutil

    from nci_analyzer.gui import build_molecule
    from nci_analyzer.wavefunction import read_wfn

    old, new = tmp_path / "old", tmp_path / "new"
    for folder in (old, new):
        folder.mkdir()
        shutil.copy(WATER, folder / "water.wfn")
    context.current_molecule = build_molecule(read_wfn(WATER))
    context.project = str(new / "copy.pmeprj")
    context.load({"wfn": str(old / "water.wfn"), "options": {}})
    qapp.processEvents()
    window = context.windows[plugin.WINDOW_ID]
    assert window.path == str(new / "water.wfn")
    window.close()


def test_project_options_are_no_defaults_and_changes_mark_the_project(context, qapp):
    from nci_analyzer import settings
    from nci_analyzer.gui import build_molecule
    from nci_analyzer.wavefunction import read_wfn

    context.current_molecule = build_molecule(read_wfn(WATER))
    options = {
        "grid_spacing": 0.4,
        "grid_margin": 1.5,
        "opacity": 0.4,
        "color_min": 0.05,
        "color_max": 0.09,
        "show_surface": False,
    }
    context.load({"wfn": WATER, "options": options})
    qapp.processEvents()
    window = context.windows[plugin.WINDOW_ID]
    assert context.modified == 0
    assert not window.show_check.isChecked()

    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    window.iso_spin.setValue(0.7)
    assert settings.load_settings() == {**settings.DEFAULTS, "isovalue": 0.7}
    window.cmax_spin.setValue(0.08)  # both limits, as they are only valid together
    stored = settings.load_settings()
    assert (stored["color_min"], stored["color_max"]) == (0.05, 0.08)

    before = context.modified
    window.show_check.setChecked(True)
    window.spacing_spin.setValue(0.25)  # not calculated yet
    assert context.modified == before + 2
    saved = context.save()["options"]
    assert saved["show_surface"] is True
    assert saved["grid_spacing"] == pytest.approx(0.25)
    window.close()


def test_typing_a_limit_does_not_move_the_other_one(context, qapp):
    from PySide6.QtTest import QTest

    window = _window_with_grid(context, qapp, WATER)
    window.open_scatter()
    for low, high in (
        (window.cmin_spin, window.cmax_spin),
        (window._scatter.x_min, window._scatter.x_max),
    ):
        low.setValue(0.005)
        high.setValue(0.05)
        high.selectAll()
        QTest.keyClicks(high.lineEdit(), "0.02")
        high.interpretText()
        assert (low.value(), high.value()) == (0.005, 0.02)

    # A button need not take the focus from the box.
    window.spacing_spin.selectAll()
    QTest.keyClicks(window.spacing_spin.lineEdit(), "0.35")
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert window.grid.spacing == pytest.approx(0.35)
    window.close()


def test_masked_and_unmasked_cube_have_different_names(
    context, qapp, tmp_path, monkeypatch
):
    window = _window_with_grid(context, qapp, WATER)
    names = []

    def save_name(_parent, _title, default, _filter):
        names.append(os.path.basename(default))
        return str(tmp_path / names[-1]), ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", save_name)
    for choice in ("RDG (rdg)", "RDG unmasked (rdg_raw)"):
        monkeypatch.setattr(
            QtWidgets.QInputDialog, "getItem", lambda *_a, _c=choice: (_c, True)
        )
        window.export_cube()
    assert names == ["h2o_631gd_rdg.cube", "h2o_631gd_rdg_raw.cube"]
    assert "Exported rdg_raw cube" in window.status.text()
    window.close()


def test_scatter_csv_tells_what_it_leaves_out(context, qapp, tmp_path, monkeypatch):
    window = _window_with_grid(context, qapp, WATER)
    window.open_scatter()
    path = tmp_path / "scatter.csv"
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName", lambda *_a: (str(path), "")
    )
    window._scatter.export_csv()
    lines = path.read_text(encoding="utf-8").splitlines()
    head = [line for line in lines if line.startswith("#")]
    assert "sign(lambda2)rho -0.05 to 0.05, RDG up to 2, rho up to 0.4" in head[2]
    shown = len(lines) - len(head) - 1
    assert head[3] == f"# Points: {shown} of {window.grid.n_points} of the grid"
    assert 0 < shown < window.grid.n_points
    window.close()


def test_scatter_csv_names_the_ecp_regions_left_out(
    context, qapp, tmp_path, monkeypatch
):
    path = tmp_path / "scatter.csv"
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName", lambda *_a: (str(path), "")
    )
    window = _window_with_grid(
        context, qapp, os.path.join(FOLDER, "pbme4_lanl2dz.wfn"), surface=False
    )
    window.open_scatter()
    window._scatter.export_csv()
    text = path.read_text(encoding="utf-8")
    assert "# Left out: the regions without core density around 1 ECP atom(s)" in text
    window.close()


def test_title_with_japanese_name_and_dollar_signs(context, qapp):
    from nci_analyzer import scatter_window

    assert scatter_window.title_fonts("water.wfn") == ["sans-serif"]
    known = {font.name for font in scatter_window.fontManager.ttflist}
    expected = [name for name in scatter_window._CJK_FONTS if name in known]
    assert scatter_window.title_fonts("水.wfn") == ["sans-serif", *expected]

    window = _window_with_grid(context, qapp, WATER)
    window.open_scatter()
    window._scatter.set_data(window.grid, window.settings, "a$_1$.wfn")
    title = window._scatter.figure.axes[0].title
    assert title.get_text().endswith("a$_1$.wfn") and not title.get_parse_math()
    window.close()


def test_status_says_when_there_is_no_surface(context, qapp):
    window = _window_with_grid(context, qapp, WATER)
    assert "No RDG" not in window.status.text()
    window.iso_spin.setValue(0.05)
    assert "No RDG = 0.05 surface where ρ is up to 0.4 a.u." in window.status.text()
    window.iso_spin.setValue(0.9)
    assert "No RDG" not in window.status.text()
    window.close()


def test_closed_window_frees_its_memory(context, qapp):
    window = _window_with_grid(context, qapp, WATER)
    window.open_scatter()
    scatter = window._scatter
    window.close()
    assert window.grid is None and window.wfn is None
    assert scatter.grid is None and not scatter.figure.axes


def _calculated(context, qapp, path):
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(str(path))
    loaded = window.status.text()
    window.spacing_spin.setValue(0.5)
    window.margin_spin.setValue(1.0)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    done = window.status.text()
    window.close()
    assert "Done" in done
    return loaded, done


def test_status_says_when_electrons_are_missing(context, qapp, tmp_path):
    with open(os.path.join(FOLDER, "h2o_631gd.wfn"), encoding="utf-8") as handle:
        head, tail = handle.read().rsplit("2.00000000", 1)
    path = tmp_path / "part.wfn"
    path.write_text(head + "1.46997463" + tail, encoding="utf-8")
    for text in _calculated(context, qapp, path):
        assert "9.47 electrons, not a whole number" in text


def test_status_names_the_region_left_out_around_an_ecp_atom(context, qapp):
    loaded, done = _calculated(context, qapp, os.path.join(FOLDER, "pbme4_lanl2dz.wfn"))
    assert "missing ECP core density on Pb1" in loaded
    assert "leave out the region around Pb1 (up to 1.49 Å)" in done
    done = _calculated(context, qapp, os.path.join(FOLDER, "h2o_631gd.wfn"))[1]
    assert "leave out" not in done and "Warning" not in done


# -- result files and cube files ---------------------------------------------


def _through_dialogs(monkeypatch, save=None, load=None):
    """Answer the file dialogs of the Results button."""
    from nci_analyzer import results_button

    dialog = results_button.QFileDialog
    several = isinstance(load, list)
    monkeypatch.setattr(dialog, "getSaveFileName", lambda *_a: (save or "", ""))
    monkeypatch.setattr(
        dialog, "getOpenFileName", lambda *_a: ("" if several else load, "")
    )
    monkeypatch.setattr(dialog, "getOpenFileNames", lambda *_a: (load, ""))


def _saved(window, monkeypatch, path):
    """Save the results of *window* with its button."""
    button = window.results_button
    button.update_actions()
    assert button.save_action.isEnabled() and button.load_action.isEnabled()
    # The ending is added; the system has asked before a name that exists comes back.
    name = str(path) if path.exists() else str(path)[: -len(".npz")]
    _through_dialogs(monkeypatch, save=name)
    button.save_action.trigger()
    assert path.is_file()
    return str(path)


def _finish(window, qapp):
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()


def _copy(target, name="water_dimer.wfn"):
    with open(os.path.join(FOLDER, name), encoding="utf-8") as handle:
        target.write_text(handle.read(), encoding="utf-8")
    return target


def _finish_or_reuse(window, qapp):
    """Calculate; an unchanged grid in memory needs no worker."""
    window.start_calculation()
    if window._worker is not None:
        assert window._worker.wait(30000)
        qapp.processEvents()


def test_results_come_back_without_the_wavefunction_file(
    context, qapp, tmp_path, monkeypatch
):
    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    window.results_button.update_actions()
    assert not window.results_button.save_action.isEnabled()
    copied = _copy(tmp_path / "copy.wfn")
    assert window.load_file(str(copied))
    window.spacing_spin.setValue(0.5)
    window.margin_spin.setValue(2.0)
    window.cutoff_spin.setValue(0.4)
    window.iso_spin.setValue(0.6)
    _finish(window, qapp)
    grid, options = window.grid, context.save()["options"]
    path = _saved(window, monkeypatch, tmp_path / "saved.npz")
    window.close()
    copied.unlink()

    context._current_molecule = None
    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.grid is None
    modified = context.modified
    _through_dialogs(monkeypatch, load=path)
    window.results_button.load_action.trigger()
    for name in ("rho", "rdg", "sign_lambda2_rho"):
        assert np.allclose(getattr(window.grid, name), getattr(grid, name), rtol=1e-6)
    assert window.grid.spacing == grid.spacing and window.grid.version == grid.version
    assert "nci_surface" in context.plotter.actors
    assert window._worker is None and context.modified == modified
    assert "calculated with v" in window.status.text()
    assert window.iso_spin.value() == 0.6
    state = json.loads(json.dumps(context.save()))
    assert state["options"] == options and state["wfn"] == path

    # The wavefunction is in the file as well.
    window.spacing_spin.setValue(0.48)
    _finish(window, qapp)
    assert window.grid.spacing == 0.48
    window.close()

    # A project that names the result file shows the results at once.
    context.plotter.actors.clear()
    context.load(state)
    for _ in range(3):
        qapp.processEvents()
    window = context.windows[plugin.WINDOW_ID]
    assert window.grid.spacing == 0.5
    assert "nci_surface" in context.plotter.actors
    window.close()


def test_results_beside_the_open_wavefunction_file(
    context, qapp, tmp_path, monkeypatch
):
    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    source = str(_copy(tmp_path / "copy.wfn"))
    assert window.load_file(source)
    window.spacing_spin.setValue(0.4)
    window.cutoff_spin.setValue(0.4)
    _finish(window, qapp)
    context.project = source  # as opened by the host
    path = _saved(window, monkeypatch, tmp_path / "saved.npz")
    molecule = context.current_molecule
    assert window.load_file(path)
    assert context.current_molecule is molecule  # the document stays
    window.follow_host()
    assert "nci_surface" in context.plotter.actors
    context.menus[MENU]()  # only raises the window
    assert window.path == path and window.grid is not None

    # Saving over the open file is no change by somebody else.
    _saved(window, monkeypatch, tmp_path / "saved.npz")
    _finish_or_reuse(window, qapp)
    assert window.path == path and "changed" not in window.status.text()

    context.project = str(_copy(tmp_path / "another.wfn"))
    window.follow_host()
    assert "nci_surface" not in context.plotter.actors
    window.close()


def test_foreign_result_files_are_refused(context, tmp_path, monkeypatch):
    from nci_analyzer.results import Results, save_results

    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    wfn, shown = window.wfn, []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "critical", lambda *a: shown.append(a[2])
    )
    foreign, damaged = str(tmp_path / "a.npz"), str(tmp_path / "b.npz")
    save_results(foreign, "Another Analyzer", Results({"wfn": wfn}))
    save_results(damaged, gui_module()._RESULTS, Results({"wfn": wfn}))
    assert not window.load_file(foreign) and "Another Analyzer" in shown[0]
    assert not window.load_file(damaged) and "results" in shown[1]
    assert window.wfn is wfn
    window.close()


def gui_module():
    from nci_analyzer import gui

    return gui


def test_exported_cubes_give_the_same_surface(context, qapp, tmp_path, monkeypatch):
    from nci_analyzer import nci

    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    window.spacing_spin.setValue(0.4)
    window.cutoff_spin.setValue(0.4)
    _finish(window, qapp)
    before = context.plotter.actors["nci_surface"]
    paths = [str(tmp_path / name) for name in ("a.cube", "b.cube")]
    for path, field in zip(paths, ("sign_lambda2_rho", "rdg")):
        nci.write_cube(path, window.wfn, window.grid, field=field)
    _through_dialogs(monkeypatch, load=paths)
    window.results_button.cube_action.trigger()
    after = context.plotter.actors["nci_surface"]
    assert after.n_points == pytest.approx(before.n_points, rel=0.01)
    assert np.allclose(after.bounds, before.bounds, atol=0.01)
    assert "cube files" in window.file_label.text()
    assert "does not store cube files" in window.status.text()
    assert not window.calc_button.isEnabled() and window.scatter_button.isEnabled()
    window.open_scatter()
    window.close_scatter()
    assert context.save() == {}

    saved = _saved(window, monkeypatch, tmp_path / "saved.npz")
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    assert window.calc_button.isEnabled()
    assert window.load_file(saved)
    assert "nci_surface" in context.plotter.actors
    assert not window.calc_button.isEnabled()

    shown = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "critical", lambda *a: shown.append(a[2])
    )
    _through_dialogs(monkeypatch, load=[paths[0], paths[0]])
    window.results_button.cube_action.trigger()
    assert "must hold RDG" in shown[0] and window.path == saved
    window.close()


OWN_MATERIAL = {"ambient": 0.1, "diffuse": 0.9, "specular": 0.2}
SOFT_MATERIAL = {"ambient": 0.65, "diffuse": 0.25, "specular": 0.0}


class MaterialPlotter(FakePlotter):
    """Gives each actor a real material, and remembers the actors it removed."""

    def __init__(self):
        super().__init__()
        self.removed = []

    @staticmethod
    def actor():
        actor = pv.Actor()
        for key, value in OWN_MATERIAL.items():
            setattr(actor.prop, key, value)
        return actor

    def add_mesh(self, mesh, name, **kwargs):
        assert not set(kwargs) & set(OWN_MATERIAL)
        super().add_mesh(mesh, name, **kwargs)
        self.actors[name] = self.actor()

    def remove_actor(self, name, render=True):
        if name in self.actors:
            self.removed.append(self.actors[name])
        super().remove_actor(name, render=render)


def _material(actor):
    return {key: getattr(actor.prop, key) for key in OWN_MATERIAL}


def _surfaces(context):
    shown = [context.plotter.actors[name] for name in ("nci_surface",)]
    assert _material(context.plotter.actors["atoms"]) == _material(pv.Actor())
    return shown


def test_soft_shading_changes_only_the_surface_and_survives_a_redraw(context, qapp):
    context.plotter = MaterialPlotter()
    window = _window_with_grid(context, qapp, WATER)
    assert window.soft_check.text() == "Soft shading"
    assert not window.soft_check.isChecked()
    first = _surfaces(context)
    assert all(_material(actor) == OWN_MATERIAL for actor in first)

    for _ in range(2):  # applied to the surface that is shown, without drawing it anew
        window.soft_check.setChecked(True)
        assert all(a is b for a, b in zip(_surfaces(context), first))
        assert all(_material(actor) == SOFT_MATERIAL for actor in first)
        window.soft_check.setChecked(False)
        assert all(a is b for a, b in zip(_surfaces(context), first))
        assert all(_material(actor) == OWN_MATERIAL for actor in first)

    window.soft_check.setChecked(True)
    window.opacity_spin.setValue(0.5)
    window.draw() if hasattr(window, "draw") else window._redraw()
    again = _surfaces(context)
    assert all(a is not b for a, b in zip(again, first))
    assert all(_material(actor) == SOFT_MATERIAL for actor in again)
    window.soft_check.setChecked(
        False
    )  # also right for a surface drawn while it was on
    assert all(_material(actor) == OWN_MATERIAL for actor in _surfaces(context))
    window.close()


def test_soft_shading_values_can_be_changed(context, qapp):
    context.plotter = MaterialPlotter()
    window = _window_with_grid(context, qapp, WATER)
    check = window.soft_check
    values = {key: spin.value() for key, spin in check.spins.items()}
    assert values == SOFT_MATERIAL
    assert not any(spin.isEnabled() for spin in check.spins.values())
    first = _surfaces(context)
    check.setChecked(True)
    assert all(spin.isEnabled() for spin in check.spins.values())
    chosen = {"ambient": 0.4, "diffuse": 0.5, "specular": 0.3}
    for key, value in chosen.items():
        check.spins[key].setValue(value)
    assert all(a is b for a, b in zip(_surfaces(context), first))
    assert all(_material(actor) == chosen for actor in first)
    window.opacity_spin.setValue(0.5)
    assert all(_material(actor) == chosen for actor in _surfaces(context))
    check.setChecked(False)
    assert not any(spin.isEnabled() for spin in check.spins.values())
    assert all(_material(actor) == OWN_MATERIAL for actor in _surfaces(context))
    check.setChecked(True)  # the values stay until the window is closed
    assert all(_material(actor) == chosen for actor in _surfaces(context))
    window.close()
    assert {key: spin.value() for key, spin in check.spins.items()} == SOFT_MATERIAL
    window = _window_with_grid(context, qapp, WATER)
    values = {key: spin.value() for key, spin in window.soft_check.spins.items()}
    assert values == SOFT_MATERIAL
    window.close()


@pytest.mark.parametrize("leave", ["close", "reject", "new document"])
def test_soft_shading_ends_with_the_window(context, qapp, leave):
    context.plotter = MaterialPlotter()
    window = _window_with_grid(context, qapp, WATER)
    window.soft_check.setChecked(True)
    shown = _surfaces(context)
    context.plotter.removed.clear()
    if leave == "new document":
        for reset in context.resets:
            reset()
    else:
        getattr(window, leave)()
    assert not window.isVisible() and not window.soft_check.isChecked()
    assert set(shown) <= set(context.plotter.removed)
    assert all(_material(actor) == OWN_MATERIAL for actor in shown)
    assert list(context.plotter.actors) == ["atoms"]
    assert _material(context.plotter.actors["atoms"]) == _material(pv.Actor())

    window = _window_with_grid(context, qapp, WATER)
    assert not window.soft_check.isChecked()
    assert all(_material(actor) == OWN_MATERIAL for actor in _surfaces(context))
    window.close()


def test_soft_shading_is_not_stored(context, qapp, tmp_path, monkeypatch):
    context.plotter = MaterialPlotter()
    window = _window_with_grid(context, qapp, WATER)
    project, modified = context.save(), context.modified
    plain = _saved(window, monkeypatch, tmp_path / "plain.npz")
    window.soft_check.setChecked(True)
    assert context.save() == project and context.modified == modified
    assert not any("soft" in key for key in window.settings)
    path = _saved(window, monkeypatch, tmp_path / "soft.npz")
    with np.load(plain) as one, np.load(path) as other:
        assert set(one.files) == set(other.files)
        assert all(np.array_equal(one[key], other[key]) for key in one.files)

    assert window.load_file(path)  # the option stays as it is
    assert window.soft_check.isChecked()
    assert all(_material(actor) == SOFT_MATERIAL for actor in _surfaces(context))
    window.close()
    assert not list(tmp_path.glob("settings.json")) or "soft" not in (
        tmp_path / "settings.json"
    ).read_text(encoding="utf-8")


def test_color_bar_can_be_switched_off(context, qapp, tmp_path, monkeypatch):
    plotter = context.plotter = MaterialPlotter()
    shown = []
    add_mesh = plotter.add_mesh

    def recorded(mesh, name, show_scalar_bar=None, **kwargs):
        shown.append(show_scalar_bar)
        add_mesh(mesh, name, show_scalar_bar=show_scalar_bar, **kwargs)

    plotter.add_mesh = recorded
    window = _window_with_grid(context, qapp, WATER)
    assert window.bar_check.isChecked() and set(shown) == {True}
    window.soft_check.setChecked(True)
    project = context.save()
    shown.clear()
    window.bar_check.setChecked(False)
    assert shown == [False]
    window.opacity_spin.setValue(0.5)
    assert shown == [False, False]
    window.opacity_spin.setValue(0.85)
    assert all(_material(actor) == SOFT_MATERIAL for actor in _surfaces(context))
    assert context.save() == project
    path = _saved(window, monkeypatch, tmp_path / "saved.npz")
    shown.clear()
    assert window.load_file(path)
    assert not window.bar_check.isChecked() and set(shown) == {False}
    shown.clear()
    window.bar_check.setChecked(True)
    assert shown == [True]
    window.bar_check.setChecked(False)
    window.close()

    shown.clear()
    window = _window_with_grid(context, qapp, WATER)
    assert window.bar_check.isChecked() and set(shown) == {True}
    window.close()


def test_color_bar_is_at_the_bottom_right_and_goes_with_the_surface(context, qapp):
    """PyVista removes a bar by itself only if it chose the place."""
    plotter = context.plotter = MaterialPlotter()
    bars = {}
    add_mesh = plotter.add_mesh

    def recorded(mesh, name, show_scalar_bar=None, scalar_bar_args=None, **kwargs):
        if show_scalar_bar and scalar_bar_args:
            bars[scalar_bar_args["title"]] = scalar_bar_args
        add_mesh(mesh, name, **kwargs)

    def remove_scalar_bar(title, render=True):
        del bars[title]

    plotter.add_mesh, plotter.remove_scalar_bar = recorded, remove_scalar_bar
    window = _window_with_grid(context, qapp, WATER)
    (bar,) = bars.values()
    assert bar["position_x"] + bar["width"] == pytest.approx(0.95)
    assert bar["position_y"] < 0.1 and not bar["vertical"]
    window.bar_check.setChecked(False)
    assert not bars
    window.bar_check.setChecked(True)
    assert len(bars) == 1
    window.close()
    assert not bars
