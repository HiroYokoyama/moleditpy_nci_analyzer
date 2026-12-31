"""The Results button of the wavefunction analyzers, shared verbatim by them."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QMenu, QMessageBox, QPushButton

from .results import ENDING
from .wavefunction import WfnError

_RESULTS_FILTER = f"Analyzer Results (*{ENDING});;All Files (*)"
_CUBE_FILTER = "Gaussian Cube Files (*.cube *.cub);;All Files (*)"


class ResultsButton(QPushButton):
    """Saves the results of *window* and loads them again.

    *window* has these methods: results_writer() returns a function that writes what is
    shown now to a path, or None; is_busy(); and load_cubes(paths) if *cubes* names the
    quantities of the cube files that make a result. *load* takes the path of a result
    file, *say* a message for the user.
    """

    def __init__(self, window, title, key, load, say, cubes=()):
        super().__init__("Results", window)
        self._window, self._title, self._key = window, title, key
        self._load, self._say, self._cubes = load, say, cubes
        self.setAutoDefault(False)
        menu = QMenu(self)
        self.save_action = menu.addAction("Save Results...", self.save)
        self.load_action = menu.addAction("Load Results...", self.load)
        self.cube_action = None
        if cubes:
            text = "Load Cube..." if len(cubes) == 1 else "Load Cubes..."
            self.cube_action = menu.addAction(text, self.load_cubes)
        menu.aboutToShow.connect(self.update_actions)
        self.setMenu(menu)
        self.setToolTip(
            "Save everything calculated in one file, and show it again later "
            "without calculating it"
        )

    def update_actions(self):
        free = not self._window.is_busy()
        self.save_action.setEnabled(free and self._window.results_writer() is not None)
        self.load_action.setEnabled(free)
        if self.cube_action is not None:
            self.cube_action.setEnabled(free)

    def _start(self):
        """The path without its ending that a file dialog starts with."""
        return os.path.splitext(self._window.path or "")[0]

    def save(self):
        write = self._window.results_writer()
        if write is None or self._window.is_busy():
            return
        start = self._start()
        if not start.endswith("_" + self._key):
            start = f"{start}_{self._key}" if start else self._key
        path, _ = QFileDialog.getSaveFileName(
            self._window, "Save Results", start + ENDING, _RESULTS_FILTER
        )
        if not path:
            return
        if not path.lower().endswith(ENDING):
            path += ENDING
            if os.path.exists(path):
                answer = QMessageBox.question(
                    self._window,
                    self._title,
                    f"{os.path.basename(path)} exists already. Replace it?",
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        problem = None
        try:
            write(path)
        except (OSError, MemoryError, TypeError, ValueError) as exc:
            problem = str(exc) or type(exc).__name__
        finally:
            QApplication.restoreOverrideCursor()
        if problem:
            QMessageBox.critical(
                self._window, self._title, f"Could not save the results:\n{problem}"
            )
        else:
            self._say(f"Saved the results to {os.path.basename(path)}.")

    def load(self):
        path, _ = QFileDialog.getOpenFileName(
            self._window,
            "Load Results",
            os.path.dirname(self._window.path or ""),
            _RESULTS_FILTER,
        )
        if path and not self._window.is_busy():
            self._load(path)

    def load_cubes(self):
        folder = os.path.dirname(self._window.path or "")
        wanted = " and ".join(self._cubes)
        if len(self._cubes) == 1:
            path, _ = QFileDialog.getOpenFileName(
                self._window, f"Load the Cube of {wanted}", folder, _CUBE_FILTER
            )
            paths = [path] if path else []
        else:
            paths, _ = QFileDialog.getOpenFileNames(
                self._window, f"Select Both Cubes: {wanted}", folder, _CUBE_FILTER
            )
            if len(paths) == 1:
                other, _ = QFileDialog.getOpenFileName(
                    self._window,
                    f"Select the Other Cube ({wanted})",
                    os.path.dirname(paths[0]),
                    _CUBE_FILTER,
                )
                paths = [*paths, other] if other else []
        if not paths or self._window.is_busy():
            return
        try:
            self._window.load_cubes(paths)
        except (OSError, MemoryError, WfnError) as exc:
            QMessageBox.critical(
                self._window, self._title, f"Could not read the cube file:\n{exc}"
            )
