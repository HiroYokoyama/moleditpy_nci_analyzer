"""Main window and 3D viewer integration for the NCI Analyzer plugin."""

from __future__ import annotations

import logging
import math
import os
import threading

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from . import _same_file, nci, settings
from .results import (
    CUBE_NOTE,
    has_orbitals,
    is_result_file,
    load_results,
    read_cube_pair,
    save_results,
    spacing_text,
)
from .results_button import ResultsButton
from .scatter_window import ScatterWindow
from .soft_shading import SoftShadingCheck
from .wavefunction import BOHR_TO_ANGSTROM, WfnError, read_wfn

_LOG = logging.getLogger(__name__)
_RESULTS = "NCI Analyzer"
_OVERLAY = "nci_surface"
#: PyVista shares one bar between equal titles: the IGMH and NCI Analyzers differ in the
#: space at the end. The line break keeps the title above the numbers.
_BAR_TITLE = "sign_lambda2_rho\n "
#: At the bottom right of the 3D view, alike in all analyzers.
COLOR_BAR = {
    "title": _BAR_TITLE,
    "vertical": False,
    "width": 0.45,
    "height": 0.08,
    "position_x": 0.5,
    "position_y": 0.03,
}
_SAME_ATOM = 0.01  # Angstrom
_SURFACE_KEYS = frozenset(
    {
        "show_surface",
        "isovalue",
        "rho_cutoff",
        "color_min",
        "color_max",
        "colormap",
        "opacity",
        "smooth",
    }
)
_SCATTER_KEYS = frozenset(
    {
        "isovalue",
        "rho_cutoff",
        "color_min",
        "color_max",
        "colormap",
        "scatter_x_min",
        "scatter_x_max",
        "scatter_y_max",
        "scatter_dpi",
    }
)


def _file_stamp(path):
    """Identity of a file on disk: (absolute path, mtime_ns, size) or None."""
    if not path:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return (os.path.abspath(path), stat.st_mtime_ns, stat.st_size)


def _remove_overlay(plotter):
    """Remove the surface and its color bar, which PyVista leaves where it was placed."""
    plotter.remove_actor(_OVERLAY, render=False)
    try:
        plotter.remove_scalar_bar(_BAR_TITLE, render=False)
    except (AttributeError, KeyError, IndexError, StopIteration):
        _LOG.debug("No color bar to remove")


def discard(window):
    """Shut down a closed window before releasing it."""
    try:
        window._stop_worker()
        window.close_scatter()
        window.timer.stop()
        window.clear_overlay()
        window.deleteLater()
    except RuntimeError:
        pass


def _format_missing_cores(wfn, missing):
    """Short human-readable list of atoms missing ECP core density."""
    names = [f"{wfn.symbols[i] or '?'}{i + 1}" for i in missing]
    if len(names) > 4:
        return ", ".join(names[:4]) + f" (+{len(names) - 4} more)"
    return ", ".join(names)


def build_molecule(wfn):
    """Build an RDKit 3D molecule from *wfn* with distance-based bonds."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    mol = Chem.RWMol()
    table = Chem.GetPeriodicTable()
    atomic_nums = []
    for symbol, charge in zip(wfn.symbols, wfn.charges):
        if float(charge) <= 0.0:
            atomic_num = 0
        else:
            lookup = "H" if symbol in ("D", "T") else symbol
            try:
                atomic_num = table.GetAtomicNumber(lookup)
            except RuntimeError:
                atomic_num = 0
        atomic_nums.append(atomic_num)
        atom = Chem.Atom(atomic_num)
        atom.SetNoImplicit(True)
        if atomic_num == 1:
            atom.SetIsotope({"D": 2, "T": 3}.get(symbol, 0))
        mol.AddAtom(atom)
    coords_ang = wfn.coords * BOHR_TO_ANGSTROM
    conf = Chem.Conformer(len(atomic_nums))
    for i, pos in enumerate(coords_ang):
        conf.SetAtomPosition(i, pos.tolist())
    mol.AddConformer(conf, assignId=True)
    real_indices = [i for i, z in enumerate(atomic_nums) if z > 0]
    if len(real_indices) == len(atomic_nums):
        result = mol.GetMol()
        try:
            rdDetermineBonds.DetermineConnectivity(result)
        except (ValueError, RuntimeError):
            pass
    else:
        # Keep ghost/dummy centers (Z=0) unbonded and prevent them from
        # stealing connectivity from nearby real atoms.
        if len(real_indices) >= 2:
            real_rw = Chem.RWMol()
            for idx in real_indices:
                atom = Chem.Atom(atomic_nums[idx])
                atom.SetNoImplicit(True)
                real_rw.AddAtom(atom)
            real_conf = Chem.Conformer(len(real_indices))
            for sub_i, idx in enumerate(real_indices):
                real_conf.SetAtomPosition(sub_i, coords_ang[idx].tolist())
            real_rw.AddConformer(real_conf, assignId=True)
            real_mol = real_rw.GetMol()
            try:
                rdDetermineBonds.DetermineConnectivity(real_mol)
            except (ValueError, RuntimeError):
                pass
            for bond in real_mol.GetBonds():
                mol.AddBond(
                    real_indices[bond.GetBeginAtomIdx()],
                    real_indices[bond.GetEndAtomIdx()],
                    bond.GetBondType(),
                )
        result = mol.GetMol()
    result.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(result)
    return result


def share_molecule(context, mol):
    """Make *mol*, whose bonds come from the distances alone, the host's molecule.

    MoleditPy then offers no 3D optimization and takes the properties from the atoms,
    as for an XYZ file read without bond orders.
    """
    mol.SetIntProp("_xyz_skip_checks", 1)
    host = context.get_main_window()
    if host is not None:
        host.is_xyz_derived = True
    context.current_molecule = mol


def same_elements(first, second):
    """Whether two RDKit molecules have the same elements in the same order."""
    if first is None or second is None:
        return False
    return [a.GetAtomicNum() for a in first.GetAtoms()] == [
        a.GetAtomicNum() for a in second.GetAtoms()
    ]


def same_geometry(first, second):
    """Whether two RDKit molecules have the same elements at the same positions."""
    if not same_elements(first, second):
        return False
    if first.GetNumConformers() == 0 or second.GetNumConformers() == 0:
        return False
    c1 = np.array(first.GetConformer().GetPositions())
    c2 = np.array(second.GetConformer().GetPositions())
    return bool(np.allclose(c1, c2, atol=_SAME_ATOM))


class _GridWorker(QThread):
    progressed = Signal(str, float)
    finished_grid = Signal(object)
    failed = Signal(str)

    def __init__(self, wfn, spacing, margin, parent=None):
        super().__init__(parent)
        self.wfn = wfn
        self.spacing = spacing
        self.margin = margin
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()
        super().requestInterruption()

    def requestInterruption(self):
        self.cancel()

    def run(self):
        try:
            grid = nci.compute_grid(
                self.wfn,
                spacing=self.spacing,
                margin=self.margin,
                progress=lambda msg, frac: (
                    None if self._cancel.is_set() else self.progressed.emit(msg, frac)
                ),
                cancelled=self._cancel.is_set,
            )
        except (
            RuntimeError,
            ValueError,
            OSError,
            MemoryError,
            np.linalg.LinAlgError,
        ) as exc:
            if not self._cancel.is_set():
                self.failed.emit(str(exc))
            return
        if not self._cancel.is_set() and grid is not None:
            self.finished_grid.emit(grid)


class NciDialog(QDialog):
    """Main dialog of the NCI Analyzer plugin."""

    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self.setWindowTitle("NCI Analyzer")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.Window)
        self.resize(440, 470)

        self.settings = settings.load_settings()
        self.wfn = None
        self.path = ""
        self.results_for = None  # the file that the host had open with these results
        self.grid = None
        self._molecule = None
        self._actor = None  # the surface as drawn last; None if there is none
        self._moved = False  # the atoms are not at the geometry of the file
        self._host_file = None  # the current file of the host at the last look
        self._other = None  # a wavefunction file the host opened after this one
        self._grid_status = ""
        self._ready_status = ""
        self._worker = None
        self._abandoned_workers = []
        self._scatter = None
        self._grid_margin = None
        self._file_stamp = None
        self._grid_file_stamp = None
        self._electron_note = ""
        self.opening = False
        self._closing = False

        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.follow_host)

        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        self.open_button = QPushButton("Open WFN/WFX File...")
        self.open_button.setAutoDefault(False)
        self.open_button.clicked.connect(self.choose_file)
        top.addWidget(self.open_button)
        self.file_label = QLabel("No file opened.")
        self.file_label.setWordWrap(True)
        top.addWidget(self.file_label, 1)
        layout.addLayout(top)

        grid_box = QGroupBox("3D Grid Calculation")
        grid_form = QFormLayout(grid_box)
        self.spacing_spin = QDoubleSpinBox()
        self.spacing_spin.setRange(0.05, 0.50)
        self.spacing_spin.setDecimals(2)
        self.spacing_spin.setSingleStep(0.02)
        self.spacing_spin.setValue(self.settings["grid_spacing"])
        grid_form.addRow("Spacing (bohr):", self.spacing_spin)

        self.margin_spin = QDoubleSpinBox()
        self.margin_spin.setRange(0.5, 10.0)
        self.margin_spin.setDecimals(1)
        self.margin_spin.setSingleStep(0.5)
        self.margin_spin.setValue(self.settings["grid_margin"])
        grid_form.addRow("Margin (bohr):", self.margin_spin)

        calc_row = QHBoxLayout()
        self.calc_button = QPushButton("Calculate NCI Grid")
        self.calc_button.setAutoDefault(False)
        self.calc_button.setEnabled(False)
        self.calc_button.clicked.connect(self.start_calculation)
        calc_row.addWidget(self.calc_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel_calculation)
        calc_row.addWidget(self.cancel_button)
        grid_form.addRow(calc_row)
        layout.addWidget(grid_box)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        surf_box = QGroupBox("Isosurface & Appearance")
        surf_form = QFormLayout(surf_box)

        self.show_check = QCheckBox("Show RDG isosurface in 3D view")
        self.show_check.setChecked(self.settings["show_surface"])
        self.show_check.toggled.connect(
            lambda on: self.change_settings({"show_surface": on})
        )
        self.bar_check = QCheckBox("Show color bar")
        self.bar_check.setChecked(True)
        self.bar_check.setToolTip(
            "Not saved: on again when the window is opened again."
        )
        self.bar_check.toggled.connect(lambda _on: self.draw())
        show_row = QHBoxLayout()
        show_row.addWidget(self.show_check)
        show_row.addWidget(self.bar_check)
        show_row.addStretch(1)
        surf_form.addRow(show_row)

        self.iso_spin = QDoubleSpinBox()
        self.iso_spin.setRange(0.05, 2.0)
        self.iso_spin.setDecimals(2)
        self.iso_spin.setSingleStep(0.05)
        self.iso_spin.setValue(self.settings["isovalue"])
        self.iso_spin.valueChanged.connect(
            lambda v: self.change_settings({"isovalue": v})
        )
        surf_form.addRow("RDG isovalue:", self.iso_spin)

        self.cutoff_spin = QDoubleSpinBox()
        self.cutoff_spin.setRange(0.005, 0.50)
        self.cutoff_spin.setDecimals(3)
        self.cutoff_spin.setSingleStep(0.005)
        self.cutoff_spin.setValue(self.settings["rho_cutoff"])
        self.cutoff_spin.valueChanged.connect(
            lambda v: self.change_settings({"rho_cutoff": v})
        )
        surf_form.addRow("ρ cutoff (a.u.):", self.cutoff_spin)

        color_range = QHBoxLayout()
        self.cmin_spin = QDoubleSpinBox()
        self.cmin_spin.setRange(-0.50, 0.50)
        self.cmin_spin.setDecimals(3)
        self.cmin_spin.setSingleStep(0.005)
        self.cmin_spin.setValue(self.settings["color_min"])
        self.cmax_spin = QDoubleSpinBox()
        self.cmax_spin.setRange(-0.50, 0.50)
        self.cmax_spin.setDecimals(3)
        self.cmax_spin.setSingleStep(0.005)
        self.cmax_spin.setValue(self.settings["color_max"])
        self.cmin_spin.valueChanged.connect(self._on_color_range)
        self.cmax_spin.valueChanged.connect(self._on_color_range)
        color_range.addWidget(self.cmin_spin)
        color_range.addWidget(QLabel("to"))
        color_range.addWidget(self.cmax_spin)
        surf_form.addRow("Color range (a.u.):", color_range)

        self.cmap_choice = QComboBox()
        for key, label in settings.COLORMAPS.items():
            self.cmap_choice.addItem(label, key)
        self.cmap_choice.setCurrentIndex(
            max(0, self.cmap_choice.findData(self.settings["colormap"]))
        )
        self.cmap_choice.currentIndexChanged.connect(
            lambda _: self.change_settings({"colormap": self.cmap_choice.currentData()})
        )
        surf_form.addRow("Color map:", self.cmap_choice)

        self.opacity_spin = QDoubleSpinBox()
        self.opacity_spin.setRange(0.05, 1.0)
        self.opacity_spin.setDecimals(2)
        self.opacity_spin.setSingleStep(0.05)
        self.opacity_spin.setValue(self.settings["opacity"])
        self.opacity_spin.valueChanged.connect(
            lambda v: self.change_settings({"opacity": v})
        )
        surf_form.addRow("Opacity:", self.opacity_spin)

        self.soft_check = SoftShadingCheck(self.context, (_OVERLAY,))
        surf_form.addRow(self.soft_check.row)

        self.smooth_check = QCheckBox("Smooth isosurface")
        self.smooth_check.setChecked(self.settings["smooth"])
        self.smooth_check.toggled.connect(
            lambda on: self.change_settings({"smooth": on})
        )
        surf_form.addRow(self.smooth_check)

        layout.addWidget(surf_box)

        bottom = QHBoxLayout()
        self.scatter_button = QPushButton("2D Scatter Plot...")
        self.scatter_button.setAutoDefault(False)
        self.scatter_button.setEnabled(False)
        self.scatter_button.clicked.connect(self.open_scatter)
        bottom.addWidget(self.scatter_button)
        self.cube_button = QPushButton("Export Cube...")
        self.cube_button.setAutoDefault(False)
        self.cube_button.setEnabled(False)
        self.cube_button.clicked.connect(self.export_cube)
        bottom.addWidget(self.cube_button)
        self.results_button = ResultsButton(
            self, "NCI Analyzer", "nci", self.load_file, self._say, ("RDG", "sign(λ₂)ρ")
        )
        bottom.addWidget(self.results_button)
        bottom.addStretch(1)
        layout.addLayout(bottom)

        self.status = QLabel("Open a .wfn or .wfx file to start.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        for spin in self.findChildren(QDoubleSpinBox):
            # Take a number when it is complete, not after each typed digit.
            spin.setKeyboardTracking(False)
        for spin in (self.spacing_spin, self.margin_spin):
            spin.valueChanged.connect(self._mark_modified)

    def _on_color_range(self):
        cmin, cmax = self.cmin_spin.value(), self.cmax_spin.value()
        if cmin >= cmax:
            step = 0.001
            if self.sender() is self.cmax_spin:
                new_min = round(cmax - step, 3)
                if new_min < self.cmin_spin.minimum():
                    new_min = self.cmin_spin.minimum()
                    cmax = round(new_min + step, 3)
                    self.cmax_spin.blockSignals(True)
                    self.cmax_spin.setValue(cmax)
                    self.cmax_spin.blockSignals(False)
                cmin = new_min
                self.cmin_spin.blockSignals(True)
                self.cmin_spin.setValue(cmin)
                self.cmin_spin.blockSignals(False)
            else:
                new_max = round(cmin + step, 3)
                if new_max > self.cmax_spin.maximum():
                    new_max = self.cmax_spin.maximum()
                    cmin = round(new_max - step, 3)
                    self.cmin_spin.blockSignals(True)
                    self.cmin_spin.setValue(cmin)
                    self.cmin_spin.blockSignals(False)
                cmax = new_max
                self.cmax_spin.blockSignals(True)
                self.cmax_spin.setValue(cmax)
                self.cmax_spin.blockSignals(False)
        self.change_settings({"color_min": cmin, "color_max": cmax})

    def _mark_modified(self, *_args):
        """Tell the host that the project would now be saved differently."""
        if self.state_for_project():
            self.context.mark_project_modified()

    def _update_settings(self, patch):
        """Take *patch* over, keep it as the user's defaults, return the changed keys."""
        old = self.settings
        self.settings = settings.sanitize({**old, **patch})
        changed = {key for key in self.settings if self.settings[key] != old[key]}
        settings.save_changes(self.settings, changed)
        return changed

    def change_settings(self, patch):
        if self._update_settings(patch):
            self._mark_modified()
        if self.grid is not None:
            if _SURFACE_KEYS.intersection(patch):
                self.draw()
            if (
                self._scatter is not None
                and self._scatter.isVisible()
                and self.sender() is not self._scatter
                and _SCATTER_KEYS.intersection(patch)
            ):
                self._scatter.set_data(self.grid, self.settings, self.path)

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Wavefunction File",
            os.path.dirname(self.path) if self.path else "",
            "Wavefunction Files (*.wfn *.wfx);;All Files (*)",
        )
        if path:
            self.load_file(path)

    def _prepare_host_for_new_file(self):
        host = self.context.get_main_window()
        if host is None:
            return True
        if not host.state_manager.check_unsaved_changes():
            return False
        self.close_scatter()
        self.clear_overlay()
        self.opening = True
        try:
            host.edit_actions_manager.clear_all(skip_check=True)
        finally:
            self.opening = False
        return True

    def _say(self, text):
        self.status.setText(text)

    def is_busy(self):
        return self._worker is not None

    def results_writer(self):
        """A function that saves the present result to a path, or None."""
        wfn, grid = self.wfn, self.grid
        if wfn is None or grid is None:
            return None
        options = {key: self.settings[key] for key in settings.PROJECT_KEYS}
        if has_orbitals(wfn):
            options["grid_spacing"] = grid.spacing
            options["grid_margin"] = self._grid_margin
        data = {"settings": options, "margin": self._grid_margin}

        def write(path):
            save_results(path, _RESULTS, nci.to_results(wfn, grid, data))
            if self.wfn is wfn and _same_file(path, self.path):
                current = self._grid_file_stamp == self._file_stamp
                self._file_stamp = _file_stamp(path)
                if current:
                    self._grid_file_stamp = self._file_stamp

        return write

    def load_cubes(self, paths):
        """Show the RDG and sign(λ₂)ρ cubes *paths*; WfnError if they do not fit."""
        rdg, sign = read_cube_pair(paths, "RDG")
        self.load_file(paths[0], saved=nci.cube_results(rdg, sign))

    def load_file(self, path, expected=None, reload=False, saved=None):
        """Read *path*, a wavefunction or a result file, unless *saved* has its content.

        The document stays if *expected*, its molecule, is given, or if *reload*
        and the file still holds the molecule that is shown.
        """
        self._stop_worker()
        # Stamp before reading: if the file changes while it is being read,
        # the next Calculate sees a mismatch and reloads instead of reusing.
        stamp = _file_stamp(path)
        kind = "results" if is_result_file(path) else "wavefunction"
        try:
            if saved is None and is_result_file(path):
                saved = load_results(path, _RESULTS)
            wfn = read_wfn(path) if saved is None else saved.wfn
            if saved is None or has_orbitals(wfn):
                nci.validate_wavefunction(wfn)
            grid = None if saved is None else nci.from_results(saved)
        except (OSError, WfnError, MemoryError) as exc:
            QMessageBox.critical(
                self,
                "NCI Analyzer",
                f"Could not read {kind}:\n{exc}",
            )
            return False
        reload = reload or saved is not None
        if reload and same_geometry(build_molecule(wfn), self.context.current_molecule):
            # Same nuclei: keep the document (2D drawing, project path) open.
            expected = self.context.current_molecule
        if expected is None and not self._prepare_host_for_new_file():
            return False
        if expected is not None and not same_geometry(build_molecule(wfn), expected):
            self.status.setText(
                f"{os.path.basename(path)} does not match the project molecule."
            )
            return False
        self.close_scatter()
        self.clear_overlay()
        self._moved, self._other, self._host_file = False, None, None
        self._grid_status = ""
        self.wfn = wfn
        self.path = path
        self._file_stamp = stamp
        self.grid = None
        self._grid_margin = None
        self._grid_file_stamp = None
        self.results_for = None
        self.calc_button.setEnabled(has_orbitals(wfn))
        self.scatter_button.setEnabled(False)
        self.cube_button.setEnabled(False)
        core_e = wfn.all_electrons - wfn.electrons
        if len(wfn.core_exponents) > 0 and abs(core_e) > 1e-6:
            e_text = f"{wfn.all_electrons:g} electrons ({core_e:g} core)"
        else:
            e_text = f"{wfn.all_electrons:g} electrons"
        if not has_orbitals(wfn):
            e_text = "cube files"
        missing = wfn.missing_cores() if has_orbitals(wfn) else []
        if missing:
            names = _format_missing_cores(wfn, missing)
            self.file_label.setText(
                f"{os.path.basename(path)} ({len(wfn.symbols)} atoms, "
                f"{e_text}; missing ECP core: {names})"
            )
        else:
            self.file_label.setText(
                f"{os.path.basename(path)} ({len(wfn.symbols)} atoms, {e_text})"
            )
        self.file_label.setToolTip(path)
        self.show_molecule(expected)
        if expected is None or reload:  # a project has its own history
            self._start_history(new_document=expected is None)
        note = nci.missing_electrons_note(wfn)
        self._electron_note = f" Warning: {note}" if note else ""
        if missing:
            names = _format_missing_cores(wfn, missing)
            text = f"Warning: missing ECP core density on {names} (no EDF)."
        else:
            text = "Press Calculate NCI Grid to compute RDG and sign(λ₂)ρ."
        self._ready_status = text + self._electron_note
        self.status.setText(self._ready_status)
        if grid is not None:
            self._show_saved(saved, grid)
        return True

    def _show_saved(self, saved, grid):
        """Show the *grid* of a result or cube file with the settings saved with it."""
        self._take_options(saved.options())
        margin = saved.data.get("margin")
        self._grid_margin = margin if isinstance(margin, (int, float)) else None
        self._grid_file_stamp = self._file_stamp
        # The host may still show the wavefunction file; the results belong to it.
        self.results_for = self._host_file = self.context.get_current_file()
        if has_orbitals(self.wfn):
            tag = f", calculated with v{saved.version}"
        else:
            tag, self._electron_note = " (cube files)", CUBE_NOTE
        self._apply_grid(grid, tag=tag, mark_modified=False)

    def _start_history(self, new_document):
        """Make the molecule the first undo state, so that Undo does not empty the host.

        In a document that was there before, only if the user has no steps to undo.
        """
        host = self.context.get_main_window()
        if host is None:
            return
        actions = host.edit_actions_manager
        unsaved = False
        if not new_document:
            if len(actions.undo_stack) > 1 or actions.redo_stack:
                return
            unsaved = host.state_manager.has_unsaved_changes
        actions.reset_history()
        host.set_has_unsaved_changes(unsaved)
        host.state_manager.update_window_title()

    def show_molecule(self, present=None):
        from rdkit import Chem

        self._molecule = build_molecule(self.wfn)
        shown = present
        if shown is None:
            shown = Chem.Mol(self._molecule)
            share_molecule(self.context, shown)
        else:
            self.context.draw_molecule_3d(shown)
        self.timer.start()
        self.context.enter_3d_viewer_mode()
        self.context.reset_3d_camera()

    def is_shown(self):
        current = self.context.current_molecule
        return (
            self.wfn is not None
            and current is not None
            and same_geometry(self._molecule, current)
        )

    def follow_host(self):
        if self.wfn is None:
            self.timer.stop()
            return
        if not same_elements(self._molecule, self.context.current_molecule):
            self._stop_worker()
            self.clear_overlay()
            self.close_scatter()
            self.wfn = None
            self.path = None
            self.grid = None
            self._grid_margin = None
            self._file_stamp = None
            self._grid_file_stamp = None
            self._molecule = None
            self.calc_button.setEnabled(False)
            self.scatter_button.setEnabled(False)
            self.cube_button.setEnabled(False)
            self.file_label.setText("No file opened.")
            self.file_label.setToolTip("")
            self.timer.stop()
            self.status.setText("Another molecule is shown; NCI results cleared.")
            return
        moved, other = not self.is_shown(), self._other_wavefunction()
        if (moved, other) != (self._moved, self._other):
            self._moved, self._other = moved, other
            self.draw()
        elif self._actor is not None and self.context.plotter is not None:
            # Only the own surface counts: other analyzers redraw theirs as well.
            if self.context.plotter.actors.get(_OVERLAY) is not self._actor:
                self.draw()

    def _other_wavefunction(self):
        """Another wavefunction file that the host has open by now, or None.

        It stays the other one when the document is then saved as a project.
        """
        path = self.context.get_current_file()
        if path == self._host_file:
            return self._other
        self._host_file = path
        if (
            not isinstance(path, str)
            or os.path.splitext(path)[1].lower() not in (".wfn", ".wfx")
            or not os.path.isfile(path)
        ):
            return self._other
        return None if _same_file(path, self.path) else path

    def _hidden_reason(self):
        """Why the result does not belong to the molecule shown, or ""."""
        name = os.path.basename(self.path or "")
        if self._other:
            other = os.path.basename(self._other)
            return (
                f"MoleditPy now shows {other}; this window still holds {name}, so its "
                "surface is hidden. Choose NCI Analyzer in the menu to load "
                f"{other}."
            )
        if self._moved:
            return (
                f"The atoms are not where {name} has them, so its NCI surface is "
                "hidden. Undo brings it back."
            )
        return ""

    def start_calculation(self):
        self.follow_host()
        if self.wfn is None or self._worker is not None:
            return
        if self._hidden_reason():
            self.status.setText(self._hidden_reason())
            return
        for spin in (self.spacing_spin, self.margin_spin):
            spin.interpretText()  # a button need not take the focus from the box
        spacing = self.spacing_spin.value()
        margin = self.margin_spin.value()
        self._update_settings({"grid_spacing": spacing, "grid_margin": margin})

        # The file may have been rewritten externally since it was loaded;
        # the in-memory wavefunction (and any grid from it) would be stale.
        # A file that is gone (moved, or its drive is) changes nothing.
        if (
            self.path
            and _file_stamp(self.path) not in (None, self._file_stamp)
            and not self.load_file(self.path, reload=True)
        ):
            # The file on disk no longer matches the loaded wavefunction,
            # so the old grid must not stay exportable as if current.
            self.close_scatter()
            self.clear_overlay()
            self.grid = None
            self._grid_margin = None
            self._grid_file_stamp = None
            self.scatter_button.setEnabled(False)
            self.cube_button.setEnabled(False)
            self.status.setText(
                "The wavefunction file changed on disk and could not be "
                "reloaded; previous NCI results cleared."
            )
            return

        if (
            self.grid is not None
            and spacing == self.grid.spacing
            and margin == self._grid_margin
            and self._grid_file_stamp == self._file_stamp
        ):
            self._apply_grid(self.grid, tag=" (in memory)", mark_modified=False)
            return

        self.open_button.setEnabled(False)
        self.calc_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.status.setText("Calculating NCI grid...")

        worker = _GridWorker(self.wfn, spacing, margin, self)
        worker.progressed.connect(self._on_progress)
        worker.finished_grid.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_worker_done)
        self._worker = worker
        worker.start()

    def _is_active_worker(self):
        sender = self.sender()
        return self._worker is not None and (sender is None or sender is self._worker)

    def _disconnect_worker(self, worker):
        for sig, slot in (
            (worker.progressed, self._on_progress),
            (worker.finished_grid, self._on_finished),
            (worker.failed, self._on_failed),
            (worker.finished, self._on_worker_done),
        ):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    def _apply_grid(self, grid, tag="", mark_modified=True):
        self.grid = grid
        self.scatter_button.setEnabled(True)
        self.cube_button.setEnabled(True)
        nx, ny, nz = grid.shape
        self._grid_status = (
            f"Done{tag}: {nx} × {ny} × {nz} grid ({grid.n_points:,} points, "
            f"spacing {spacing_text(grid.spacing)} bohr)."
            f"{self._core_note(grid)}{self._electron_note}"
        )
        self.draw()
        if mark_modified:
            self.context.mark_project_modified()
        if self._scatter is not None and self._scatter.isVisible():
            self._scatter.set_data(self.grid, self.settings, self.path)

    def _core_note(self, grid):
        """Name the regions that the surface and the plot leave out."""
        if not grid.core_regions:
            return ""
        parts = []
        for center, limits in grid.core_regions[:4]:
            index = int(np.linalg.norm(self.wfn.coords - center, axis=1).argmin())
            parts.append(
                f"{self.wfn.symbols[index] or '?'}{index + 1} "
                f"(up to {limits.max() * BOHR_TO_ANGSTROM:.2f} Å)"
            )
        more = len(grid.core_regions) - len(parts)
        if more:
            parts.append(f"{more} more")
        return (
            " No core density (ECP): the surface, the scatter plot and the masked RDG "
            f"cube leave out the region around {', '.join(parts)}."
        )

    def _on_progress(self, text, frac):
        if not self._is_active_worker():
            return
        self.status.setText(text)
        self.progress.setValue(round(100 * max(0.0, min(1.0, frac))))

    def _on_finished(self, grid):
        if not self._is_active_worker():
            return
        self._grid_margin = self._worker.margin
        self._grid_file_stamp = self._file_stamp
        self._apply_grid(grid)

    def _on_failed(self, message):
        if not self._is_active_worker():
            return
        self.status.setText(f"Calculation failed: {message}")
        QMessageBox.critical(self, "NCI Analyzer", f"Calculation failed:\n{message}")

    def _on_worker_done(self):
        if not self._is_active_worker():
            return
        worker = self._worker
        self._worker = None
        self._disconnect_worker(worker)
        worker.deleteLater()
        self.progress.setVisible(False)
        self.open_button.setEnabled(True)
        self.calc_button.setEnabled(has_orbitals(self.wfn))
        self.cancel_button.setEnabled(False)

    def _cancel_calculation(self):
        if self._worker is None:
            return
        self._stop_worker()
        text = "Calculation cancelled."
        if self.grid is not None:
            text += (
                f" Still showing the previous grid "
                f"(spacing {spacing_text(self.grid.spacing)} bohr)."
            )
        self.status.setText(text)

    def _stop_worker(self):
        worker = self._worker
        if worker is not None:
            self._worker = None
            self._disconnect_worker(worker)
            worker.requestInterruption()
            if worker.wait(5000):
                worker.deleteLater()
            else:
                worker.setParent(None)
                abandoned = self._abandoned_workers
                abandoned.append(worker)

                def _release(w=worker, pool=abandoned):
                    try:
                        pool.remove(w)
                    except ValueError:
                        pass
                    w.deleteLater()

                worker.finished.connect(_release)
                if not worker.isRunning():
                    _release()
            self.progress.setVisible(False)
            self.open_button.setEnabled(True)
            self.calc_button.setEnabled(has_orbitals(self.wfn))
            self.cancel_button.setEnabled(False)

    def clear_overlay(self):
        self._actor = None
        plotter = self.context.plotter
        if plotter is not None:
            try:
                _remove_overlay(plotter)
                plotter.render()
            except RuntimeError:
                pass

    def draw(self):
        plotter = self.context.plotter
        if plotter is None:
            return
        self._actor = None
        status = self._grid_status or self._ready_status
        try:
            _remove_overlay(plotter)
            hidden = self._hidden_reason()
            if hidden or self.grid is None or not self.settings["show_surface"]:
                plotter.render()
                self.status.setText(hidden or status)
                return
            mesh = nci.isosurface_mesh(
                self.grid,
                isovalue=self.settings["isovalue"],
                rho_cutoff=self.settings["rho_cutoff"],
                smooth=self.settings["smooth"],
            )
            if mesh is not None:
                plotter.add_mesh(
                    mesh,
                    name=_OVERLAY,
                    scalars="sign_lambda2_rho",
                    cmap=settings.colormap(self.settings["colormap"]),
                    clim=[self.settings["color_min"], self.settings["color_max"]],
                    opacity=self.settings["opacity"],
                    show_scalar_bar=self.bar_check.isChecked(),
                    scalar_bar_args=COLOR_BAR,
                    reset_camera=False,
                    render=False,
                )
                self._actor = plotter.actors.get(_OVERLAY)
                self.soft_check.apply()
            else:
                status += (
                    f" No RDG = {self.settings['isovalue']:.2f} surface where ρ is up "
                    f"to {self.settings['rho_cutoff']:g} a.u."
                )
            plotter.render()
            self.status.setText(status)
        except (MemoryError, RuntimeError, ValueError) as exc:
            # draw() runs from settings slots; a failed isosurface build
            # (out of memory, PyVista/VTK error) must not propagate there.
            _LOG.exception("Could not draw NCI isosurface")
            self._actor = None
            try:
                _remove_overlay(plotter)
            except (RuntimeError, ValueError, KeyError, AttributeError):
                _LOG.debug("Could not remove NCI overlay actor after draw failure")
            self.status.setText(f"Could not draw isosurface: {exc}")

    def open_scatter(self):
        if self.grid is None:
            return
        if self._scatter is None:
            self._scatter = ScatterWindow(self.settings, self)
            self._scatter.settings_changed.connect(self.change_settings)
        self._scatter.set_data(self.grid, self.settings, self.path)
        self._scatter.show()
        self._scatter.raise_()
        self._scatter.activateWindow()

    def export_cube(self):
        grid, wfn = self.grid, self.wfn
        if grid is None or wfn is None:
            return
        choices = [
            "RDG (rdg)",
            "RDG unmasked (rdg_raw)",
            "sign(λ₂)ρ (sign_lambda2_rho)",
        ]
        choice, ok = QInputDialog.getItem(
            self,
            "Export Gaussian Cube",
            "Select scalar field to export:",
            choices,
            0,
            False,
        )
        if not ok or self.grid is not grid or self.wfn is not wfn:
            return
        if "sign_lambda2_rho" in choice:
            name = field = "sign_lambda2_rho"
            rho_cutoff = None
        elif "unmasked" in choice or "rdg_raw" in choice:
            name, field, rho_cutoff = "rdg_raw", "rdg", None
        else:
            name, field, rho_cutoff = "rdg", "rdg", self.settings["rho_cutoff"]
        stem = os.path.splitext(os.path.basename(self.path))[0] if self.path else "nci"
        default_dir = os.path.dirname(self.path) if self.path else ""
        default_path = os.path.join(default_dir, f"{stem}_{name}.cube")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Gaussian Cube",
            default_path,
            "Gaussian Cube Files (*.cube *.cub);;All Files (*)",
        )
        if not path or self.grid is not grid or self.wfn is not wfn:
            return
        try:
            nci.write_cube(path, wfn, grid, field=field, rho_cutoff=rho_cutoff)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(
                self, "NCI Analyzer", f"Could not export cube file:\n{exc}"
            )
            return
        self.status.setText(f"Exported {name} cube to {os.path.basename(path)}.")

    def close_scatter(self):
        if self._scatter is not None:
            try:
                self._scatter.grid = None
                self._scatter.figure.clear()
                self._scatter.close()
            except RuntimeError:
                self._scatter = None

    def state_for_project(self):
        if not self.isVisible() or not self.path or self._other or not self.is_shown():
            return {}
        if not has_orbitals(self.wfn):  # two cube files do not fit into an entry
            return {}
        boxes = {
            "grid_spacing": self.spacing_spin.value(),
            "grid_margin": self.margin_spin.value(),
        }
        return {
            "wfn": self.path,
            "options": {
                **{key: self.settings[key] for key in settings.PROJECT_KEYS},
                **boxes,
            },
        }

    def restore(self, path, options=None):
        expected = self.context.current_molecule
        if expected is None:
            return False
        if not self.load_file(path, expected=expected):
            return False
        if isinstance(options, dict):
            self._take_options(options)
            if self.grid is not None:
                self.draw()
        return True

    def _take_options(self, options):
        """Use the settings of a project or result file, but not as new defaults."""
        if options:
            self.settings = settings.sanitize({**self.settings, **options})
            spin_bindings = (
                (self.spacing_spin, "grid_spacing"),
                (self.margin_spin, "grid_margin"),
                (self.iso_spin, "isovalue"),
                (self.cutoff_spin, "rho_cutoff"),
                (self.cmin_spin, "color_min"),
                (self.cmax_spin, "color_max"),
                (self.opacity_spin, "opacity"),
            )
            widgets = (
                *(spin for spin, _ in spin_bindings),
                self.show_check,
                self.cmap_choice,
                self.smooth_check,
            )
            for widget in widgets:
                widget.blockSignals(True)
            try:
                for spin, key in spin_bindings:
                    val = self.settings[key]
                    if (
                        isinstance(val, (int, float))
                        and not isinstance(val, bool)
                        and math.isfinite(val)
                    ):
                        spin.setValue(float(val))
                self.show_check.setChecked(bool(self.settings["show_surface"]))
                self.cmap_choice.setCurrentIndex(
                    max(0, self.cmap_choice.findData(self.settings["colormap"]))
                )
                self.smooth_check.setChecked(bool(self.settings["smooth"]))
            finally:
                for widget in widgets:
                    widget.blockSignals(False)

    def reject(self):
        if self._closing:
            super().reject()
        else:
            self.close()

    def closeEvent(self, event):
        self._closing = True
        try:
            self._stop_worker()
            self.close_scatter()
            self.timer.stop()
            self.soft_check.reset()
            self.clear_overlay()
            # A closed window is not used again: free its memory.
            self.wfn = self.grid = self._molecule = None
            self.path = ""
            super().closeEvent(event)
        finally:
            self._closing = False
