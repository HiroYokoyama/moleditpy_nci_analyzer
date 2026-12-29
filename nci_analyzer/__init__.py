"""Plugin entry points and metadata for the NCI Analyzer plugin."""

import logging
import ntpath
import os

PLUGIN_NAME = "NCI Analyzer"
PLUGIN_VERSION = "0.1.7"
PLUGIN_AUTHOR = "HiroYokoyama"
PLUGIN_DESCRIPTION = (
    "Non-covalent interaction (NCI / RDG) analysis of wavefunction files (.wfn, .wfx): "
    "evaluates the reduced density gradient and sign(lambda2)*rho on a 3D grid, "
    "renders color-mapped RDG isosurfaces in the 3D view, and plots 2D RDG vs. "
    "sign(lambda2)*rho scatter diagrams."
)
PLUGIN_CATEGORY = "Analysis"
PLUGIN_TAGS = ["Analysis", "DFT", "Wavefunction"]
PLUGIN_DEPENDENCIES = ["matplotlib>=3.6.2"]
PLUGIN_OPTIONAL_DEPENDENCIES = []
PLUGIN_SUPPORTED_MOLEDITPY_VERSION = ">=5.0.0, <6.0.0"
PLUGIN_SUPPORTED_PYTHON_VERSION = ">=3.9"
PLUGIN_LICENSE = "LGPL-3.0-or-later"

WINDOW_ID = "nci_analyzer"
_LOG = logging.getLogger(__name__)


def _current_wfn_file(context):
    """Return the host's current file path if it is an existing .wfn/.wfx file."""
    get_file = getattr(context, "get_current_file", None)
    path = get_file() if callable(get_file) else None
    if (
        isinstance(path, str)
        and os.path.splitext(path)[1].lower() in (".wfn", ".wfx")
        and os.path.isfile(path)
    ):
        return path
    return None


def _open_window(context, auto_load=False):
    """Show the window, reusing an open one."""
    from .gui import NciDialog, discard

    window = context.get_window(WINDOW_ID)
    try:
        visible = window is not None and window.isVisible()
    except RuntimeError:
        window = None
        visible = False
    if not visible:
        old, window = window, NciDialog(context, context.get_main_window())
        context.register_window(WINDOW_ID, window)
        if old is not None:
            discard(old)
    window.show()
    window.raise_()
    window.activateWindow()
    if auto_load and not window.path:
        current = _current_wfn_file(context)
        if current:
            window.load_file(current)
            if window.path == current and hasattr(context, "set_current_file"):
                context.set_current_file(current)
    return window


def _find_file(path, project):
    """*path*, or the file of that name beside *project*, or None."""
    beside = os.path.join(os.path.dirname(project or ""), ntpath.basename(path))
    for candidate in (path, beside if project else ""):
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def initialize(context):
    """Register the menu entry, project handlers and reset handler."""

    def handle_reset():
        window = context.get_window(WINDOW_ID)
        try:
            if window is not None and not window.opening:
                window.close()
        except RuntimeError as exc:
            _LOG.warning("NCI Analyzer: closing the window on reset failed: %s", exc)

    def save_state():
        window = context.get_window(WINDOW_ID)
        try:
            return window.state_for_project() if window is not None else {}
        except RuntimeError:
            return {}

    def load_state(state):
        path = state.get("wfn") if isinstance(state, dict) else None
        if not isinstance(path, str) or not path:
            return
        from PySide6.QtCore import QTimer

        QTimer.singleShot(0, lambda: reopen(path, state.get("options")))

    def reopen(path, options):
        if context.current_molecule is None:
            return
        found = _find_file(path, context.get_current_file())
        if found is None:
            context.show_status_message(
                f"NCI Analyzer: {ntpath.basename(path)} was not found."
            )
            return
        _open_window(context).restore(found, options)

    context.register_save_handler(save_state)
    context.register_load_handler(load_state)
    context.register_document_reset_handler(handle_reset)
    context.add_menu_action(
        "Analysis/Wavefunction/NCI Analyzer...",
        lambda: _open_window(context, auto_load=True),
    )
