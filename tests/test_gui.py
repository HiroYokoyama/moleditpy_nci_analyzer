"""Headless GUI and host-integration tests for the NCI Analyzer plugin."""

import os
from unittest.mock import MagicMock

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


@pytest.fixture
def context(qapp):
    ctx = FakeContext()
    plugin.initialize(ctx)
    yield ctx
    for reset in ctx.resets:
        reset()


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
    assert context.modified == 1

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


def test_scalar_bar_actor_does_not_trigger_redraw_loop(context, qapp, tmp_path):
    context.menus["Analysis/Wavefunction/NCI Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))

    # Simulate PyVista adding a scalar bar actor to plotter.actors & plotter.scalar_bars
    bar_actor = object()
    context.plotter.scalar_bars = {"sign_lambda2_rho": bar_actor}
    context.plotter.actors["vtkScalarBarActor(Addr=1234)"] = bar_actor

    assert not window.host_has_redrawn()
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
