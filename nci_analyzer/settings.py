"""Persistent settings for the NCI Analyzer plugin."""

from __future__ import annotations

import json
import logging
import math
import os

_LOG = logging.getLogger(__name__)
SETTINGS_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "settings.json"
)

COLORMAPS = {
    "bgr": "Blue-Green-Red",
    "jet": "Rainbow (jet)",
    "turbo": "Rainbow (turbo)",
    "bwr": "Blue-White-Red (bwr)",
    "coolwarm": "Cool-Warm",
    "seismic": "Seismic",
    "viridis": "Viridis",
}

DEFAULTS = {
    "grid_spacing": 0.20,
    "grid_margin": 3.0,
    "show_surface": True,
    "isovalue": 0.50,
    "rho_cutoff": 0.05,
    "color_min": -0.035,
    "color_max": 0.020,
    "colormap": "bgr",
    "opacity": 0.85,
    "smooth": True,
    "scatter_x_min": -0.05,
    "scatter_x_max": 0.05,
    "scatter_y_max": 2.0,
    "scatter_dpi": 300,
}

_BOUNDS = {
    "grid_spacing": (0.05, 0.50),
    "grid_margin": (0.5, 10.0),
    "isovalue": (0.05, 2.0),
    "rho_cutoff": (0.005, 0.50),
    "color_min": (-0.50, 0.50),
    "color_max": (-0.50, 0.50),
    "opacity": (0.05, 1.0),
    "scatter_x_min": (-0.50, 0.50),
    "scatter_x_max": (-0.50, 0.50),
    "scatter_y_max": (0.2, 10.0),
    "scatter_dpi": (72, 600),
}

#: Stored in a project: everything that changes what is shown.
PROJECT_KEYS = tuple(key for key in DEFAULTS if key != "scatter_dpi")

#: Limits that are only valid together.
_PAIRS = (("color_min", "color_max"), ("scatter_x_min", "scatter_x_max"))

_CHOICES = {
    "colormap": COLORMAPS,
}


def colormap(name):
    """Return what matplotlib and PyVista take as cmap for a COLORMAPS key.

    "bgr" is the plain blue-green-red scale of the NCI literature, which
    matplotlib does not have: weak interactions near zero stay green.
    """
    if name != "bgr":
        return name
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "blue_green_red", ["#0000ff", "#00ff00", "#ff0000"]
    )


def sanitize(raw):
    """Return a clean settings dict merged over DEFAULTS."""
    clean = dict(DEFAULTS)
    if not isinstance(raw, dict):
        return clean
    for key, default in DEFAULTS.items():
        if key not in raw:
            continue
        val = raw[key]
        if isinstance(default, bool):
            if isinstance(val, bool):
                clean[key] = val
        elif key in _CHOICES:
            if isinstance(val, str) and val in _CHOICES[key]:
                clean[key] = val
        elif key in _BOUNDS:
            lo, hi = _BOUNDS[key]
            if (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(val)
            ):
                v = int(val) if isinstance(default, int) else float(val)
                if lo <= v <= hi:
                    clean[key] = v
    if clean["color_min"] >= clean["color_max"]:
        clean["color_min"] = DEFAULTS["color_min"]
        clean["color_max"] = DEFAULTS["color_max"]
    if clean["scatter_x_min"] >= clean["scatter_x_max"]:
        clean["scatter_x_min"] = DEFAULTS["scatter_x_min"]
        clean["scatter_x_max"] = DEFAULTS["scatter_x_max"]
    return clean


def load_settings(path=None):
    if path is None:
        path = SETTINGS_FILE
    try:
        with open(path, encoding="utf-8") as handle:
            return sanitize(json.load(handle))
    except (OSError, ValueError):
        return dict(DEFAULTS)


def save_changes(values, changed, path=None):
    """Store only the keys *changed*: the rest may come from a project, not the user."""
    keys = set(changed)
    for pair in _PAIRS:
        if keys.intersection(pair):
            keys.update(pair)
    if keys:
        save_settings({**load_settings(path), **{k: values[k] for k in keys}}, path)


def save_settings(values, path=None):
    if path is None:
        path = SETTINGS_FILE
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(sanitize(values), handle, indent=2)
    except OSError as exc:
        _LOG.warning("NCI Analyzer: saving settings failed: %s", exc)
