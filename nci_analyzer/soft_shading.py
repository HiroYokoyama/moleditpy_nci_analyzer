"""The Soft shading option of the surface analyzers, shared verbatim by them."""

from __future__ import annotations

from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel

#: Mostly ambient light: the surface keeps its color where it turns away from the light.
SOFT = {"ambient": 0.65, "diffuse": 0.25, "specular": 0.0}


class SoftShadingCheck(QCheckBox):
    """Changes the material of the actors called *names* in the 3D view while checked.

    The actors get their own values back when it is unchecked. Nothing else in the 3D
    view is changed, and the option is not stored anywhere. *row* is the line with
    the check box and the boxes of the values, for the layout of the window.
    """

    def __init__(self, context, names):
        super().__init__("Soft shading")
        self._context, self._names = context, names
        self._before = {}  # name: (changed actor, its own values)
        self.setToolTip(
            "Draw the isosurface with weaker shadows, so that it looks brighter.\n"
            "Not saved: off again when the window is closed."
        )
        self.spins = {}
        self.row = QHBoxLayout()
        self.row.addWidget(self)
        for key, tip in (
            ("ambient", "Light that reaches every part of the surface equally"),
            ("diffuse", "Light that depends on the direction of the surface"),
            ("specular", "Bright highlights"),
        ):
            spin = self.spins[key] = QDoubleSpinBox()
            spin.setDecimals(2)
            spin.setRange(0.0, 1.0)
            spin.setSingleStep(0.05)
            spin.setValue(SOFT[key])
            spin.setToolTip(tip)
            spin.valueChanged.connect(self._on_changed)
            for widget in (QLabel(f"{key.capitalize()}:"), spin):
                self.row.addWidget(widget)
                widget.setEnabled(False)
                self.toggled.connect(widget.setEnabled)
        self.row.addStretch(1)
        self.toggled.connect(self._on_changed)

    def apply(self):
        """Set the material of the surfaces; call this after drawing them."""
        plotter = self._context.plotter
        if plotter is None:
            return
        for name in self._names:
            changed, own = self._before.pop(name, (None, None))
            actor = plotter.actors.get(name)
            if actor is None:
                continue
            if self.isChecked():
                if changed is not actor:
                    own = {key: getattr(actor.prop, key) for key in SOFT}
                self._before[name] = actor, own
                values = {key: spin.value() for key, spin in self.spins.items()}
            elif changed is actor:
                values = own
            else:
                continue
            for key, value in values.items():
                setattr(actor.prop, key, value)

    def _on_changed(self):
        try:
            self.apply()
            if self._context.plotter is not None:
                self._context.plotter.render()
        except RuntimeError:  # the 3D view is already gone
            self._before.clear()

    def reset(self):
        """Switch the option off; call this before the window is closed."""
        self.setChecked(False)
        for key, spin in self.spins.items():
            spin.setValue(SOFT[key])
