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


@pytest.fixture
def context(qapp):
    ctx = FakeContext()
    plugin.initialize(ctx)
    yield ctx
    for reset in ctx.resets:
        reset()


def test_open_calculate_scatter_and_project_roundtrip(context, qapp):
    context.menus["Extensions/NCI Analyzer..."]()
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
    window.close()
