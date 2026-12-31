"""Result files of the wavefunction analyzers, and reading Gaussian cube files.

A result file is a compressed NumPy archive (.npz) without pickled objects. It holds
the wavefunction as well, so it can be shown and calculated again without the .wfn or
.wfx file. This module is shared verbatim by the plugins, as is wavefunction.py.
"""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
import zlib
from dataclasses import dataclass, field

import numpy as np

from .wavefunction import (
    _ELEMENTS,
    BOHR_TO_ANGSTROM,
    TYPE_POWERS,
    Wavefunction,
    WfnError,
)

ENDING = ".npz"
CUBE_NOTE = (
    " A project does not store cube files; use Results > Save Results to keep them."
)
_FORMAT = "moleditpy-wavefunction-results"
_FORMAT_VERSION = 1
_TYPES = {power: k for k, power in enumerate(TYPE_POWERS, 1)}
_WFN_ARRAYS = (
    "coords",
    "charges",
    "centers",
    "exponents",
    "powers",
    "occupations",
    "coefficients",
    "core_centers",
    "core_exponents",
    "core_coefficients",
)
_WFN_VALUES = ("title", "alpha_electrons", "beta_electrons", "multiplicity")


@dataclass
class Results:
    """What a result file holds."""

    wfns: dict  # name: Wavefunction
    arrays: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)  # anything that JSON knows
    version: str = ""  # of the plugin that calculated them

    @property
    def wfn(self):
        return self.wfns["wfn"]

    def array(self, name, *shape):
        """An array of finite numbers; None in *shape* allows any length."""
        try:
            values = np.asarray(self.arrays[name], dtype=float)
        except KeyError as exc:
            raise WfnError(
                f"The result file is incomplete: {name} is missing."
            ) from exc
        except (TypeError, ValueError) as exc:
            raise WfnError(f"The result file is damaged: {name}.") from exc
        fits = values.ndim == len(shape) and all(
            want is None or have == want for have, want in zip(values.shape, shape)
        )
        if not fits or not np.isfinite(values).all():
            raise WfnError(f"The result file is damaged: {name}.")
        return values

    def set_box(self, origin, spacing):
        """Note where the points of the 3D arrays are, in bohr."""
        self.arrays["origin"] = np.asarray(origin, dtype=float)
        self.arrays["spacing"] = np.atleast_1d(np.asarray(spacing, dtype=float))

    def box(self):
        """(origin, spacing); the spacing is an array if it differs between the axes."""
        spacing = self.array("spacing", None)
        if len(spacing) not in (1, 3) or (spacing <= 0).any():
            raise WfnError("The result file is damaged: spacing.")
        return (
            self.array("origin", 3),
            float(spacing[0]) if len(spacing) == 1 else spacing,
        )

    def options(self):
        """The saved settings, which the caller has to check."""
        options = self.data.get("settings")
        return options if isinstance(options, dict) else {}


def is_result_file(path):
    return isinstance(path, str) and path.lower().endswith(ENDING)


def has_orbitals(wfn):
    """False for the atoms of a cube file, from which nothing can be calculated."""
    return wfn is not None and len(wfn.exponents) > 0


def save_results(path, plugin, results):
    """Write *results* of *plugin* to *path*; an older file stays if that fails."""
    header = {
        "format": _FORMAT,
        "format_version": _FORMAT_VERSION,
        "plugin": plugin,
        "version": results.version,
        "data": results.data,
        "wavefunctions": {},
    }
    content = {}
    for name, wfn in results.wfns.items():
        for key in _WFN_ARRAYS:
            content[f"{name}.{key}"] = getattr(wfn, key)
        if wfn.energies is not None:
            content[f"{name}.energies"] = np.asarray(wfn.energies, dtype=float)
        values = {key: getattr(wfn, key) for key in _WFN_VALUES}
        values["symbols"] = list(wfn.symbols)
        values["spins"] = None if wfn.spins is None else list(wfn.spins)
        header["wavefunctions"][name] = values
    for name, values in results.arrays.items():
        values = np.asarray(values)
        # Seven digits are more than a cube file has.
        if values.ndim == 3 and values.dtype == np.float64:
            values = values.astype(np.float32)
        content[f"result.{name}"] = values
    content["header"] = np.array(json.dumps(header, default=_plain))
    handle, temporary = tempfile.mkstemp(
        dir=os.path.dirname(os.path.abspath(path)), suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "wb") as stream:
            np.savez_compressed(stream, **content)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} cannot be saved")


def load_results(path, plugin):
    """The Results of *plugin* in *path*; OSError or WfnError if there are none."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            header = json.loads(str(archive["header"][()]))
            if header["format"] != _FORMAT:
                raise WfnError("This is not a result file of a wavefunction analyzer.")
            if header["plugin"] != plugin:
                raise WfnError(f"The file holds results of the {header['plugin']}.")
            if header["format_version"] > _FORMAT_VERSION:
                raise WfnError("The file is from a newer version of the plugin.")
            wfns = {
                name: _wavefunction(archive, name, values)
                for name, values in header["wavefunctions"].items()
            }
            arrays = {
                key[len("result.") :]: archive[key]
                for key in archive.files
                if key.startswith("result.")
            }
            data, version = dict(header["data"]), str(header["version"])
    except WfnError:
        raise
    except (KeyError, IndexError) as exc:
        raise WfnError("This is not a result file of a wavefunction analyzer.") from exc
    except (
        AttributeError,
        EOFError,
        TypeError,
        ValueError,
        zipfile.BadZipFile,
        zlib.error,
    ) as exc:
        raise WfnError(f"The result file cannot be read: {exc}") from exc
    return Results(wfns, arrays, data, version)


def _wavefunction(archive, name, values):
    parts = {key: archive[f"{name}.{key}"] for key in _WFN_ARRAYS}
    symbols = [str(s) for s in values["symbols"]]
    centers, core_centers = parts["centers"], parts["core_centers"]
    count = len(parts["exponents"])
    if (
        not symbols
        or parts["coords"].shape != (len(symbols), 3)
        or parts["charges"].shape != (len(symbols),)
        or centers.shape != (count,)
        or parts["powers"].shape != (count, 3)
        or parts["coefficients"].shape != (len(parts["occupations"]), count)
        or not core_centers.shape
        == parts["core_exponents"].shape
        == parts["core_coefficients"].shape
        or any(
            ((which < 0) | (which >= len(symbols))).any()
            for which in (centers, core_centers)
        )
    ):
        raise ValueError("the wavefunction is damaged")
    wfn = Wavefunction(
        symbols,
        parts["coords"],
        parts["charges"],
        centers,
        [_TYPES[tuple(int(n) for n in power)] for power in parts["powers"]],
        parts["exponents"],
        parts["coefficients"],
        parts["occupations"],
    )
    wfn.core_centers = core_centers.astype(int)
    wfn.core_exponents = parts["core_exponents"]
    wfn.core_coefficients = parts["core_coefficients"]
    for key in _WFN_VALUES:
        setattr(wfn, key, values[key])
    spins = values["spins"]
    if spins is not None and len(spins) != len(wfn.occupations):
        raise ValueError("the wavefunction is damaged")
    wfn.spins = spins
    if f"{name}.energies" in archive.files:
        wfn.energies = archive[f"{name}.energies"]
    return wfn


@dataclass
class Cube:
    """The atoms and the values of a cube file, in bohr."""

    comment: str
    atoms: Wavefunction  # without orbitals
    origin: np.ndarray
    spacing: float | np.ndarray  # one for each axis if they differ
    values: np.ndarray  # (nx, ny, nz)


def read_cube(path):
    """Read a Gaussian cube file with one value per point and axes along x, y, z."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        lines = [handle.readline() for _ in range(6)]
        try:
            head = [line.replace("D", "E").split() for line in lines[2:]]
            n_atoms = int(head[0][0])
            origin = np.array([float(v) for v in head[0][1:4]])
            counts = [int(line[0]) for line in head[1:]]
            axes = np.array([[float(v) for v in line[1:4]] for line in head[1:]])
            if len(origin) != 3 or axes.shape != (3, 3) or 0 in counts:
                raise ValueError("unexpected header")
            if len(head[0]) > 4 and int(head[0][4]) != 1:
                raise WfnError("Cube files with several values per point are not read.")
            atoms = [handle.readline().split()[:5] for _ in range(abs(n_atoms))]
            numbers = [int(atom[0]) for atom in atoms]
            charges = [float(atom[1]) for atom in atoms]
            coords = np.array([[float(v) for v in atom[2:5]] for atom in atoms])
            rest = handle.read().replace("D", "E").split()
            if n_atoms < 0:  # the numbers of the orbitals in the file
                if int(rest[0]) != 1:
                    raise WfnError(
                        "Cube files with several values per point are not read."
                    )
                rest = rest[2:]
            values = np.array(rest, dtype=float)
        except (IndexError, ValueError) as exc:
            if isinstance(exc, WfnError):
                raise
            raise WfnError(
                f"{os.path.basename(path)} is not a readable cube file."
            ) from exc
    shape = tuple(abs(n) for n in counts)
    if not atoms or coords.shape != (len(atoms), 3):
        raise WfnError(f"{os.path.basename(path)} has no atoms.")
    if min(shape) < 2 or values.size != np.prod(shape):
        raise WfnError(f"{os.path.basename(path)} is incomplete.")
    if not all(np.isfinite(part).all() for part in (values, origin, axes, coords)):
        raise WfnError(f"{os.path.basename(path)} has values that are not numbers.")
    if counts[0] < 0:  # lengths in angstrom
        origin, axes, coords = (p / BOHR_TO_ANGSTROM for p in (origin, axes, coords))
    steps = np.diag(axes)
    if (steps <= 0).any() or np.abs(axes - np.diag(steps)).max() > 1e-4 * steps.min():
        raise WfnError(
            f"The grid of {os.path.basename(path)} is not parallel to the x, y and z axes."
        )
    if any(not 0 <= z < len(_ELEMENTS) for z in numbers):
        raise WfnError(f"{os.path.basename(path)} has an unknown element.")
    symbols = [_ELEMENTS[z] or "X" for z in numbers]
    # Some programs write 0 as the charge of every atom.
    charges = [q if q > 0 or z == 0 else float(z) for q, z in zip(charges, numbers)]
    empty = np.zeros(0)
    return Cube(
        " ".join(line.strip() for line in lines[:2]),
        Wavefunction(
            symbols, coords, charges, empty, [], empty, np.zeros((0, 0)), empty
        ),
        origin,
        float(steps[0]) if np.ptp(steps) < 1e-6 else steps,
        values.reshape(shape),
    )


def read_cube_pair(paths, name):
    """(cube of *name*, cube of sign(lambda2)*rho) in whichever order they are given.

    Only the second has negative values.
    """
    if len(paths) != 2:
        raise WfnError(f"Two cube files are needed: {name} and sign(λ₂)ρ.")
    cubes = sorted((read_cube(path) for path in paths), key=_lowest, reverse=True)
    if _lowest(cubes[0]) < 0 or _lowest(cubes[1]) >= 0:
        raise WfnError(
            f"One cube file must hold {name}, which is never negative, and the other "
            "sign(λ₂)ρ, which has negative values."
        )
    first, second = cubes
    if (
        first.values.shape != second.values.shape
        or not np.allclose(first.origin, second.origin, atol=1e-3)
        or not np.allclose(first.spacing, second.spacing, atol=1e-4)
        or first.atoms.symbols != second.atoms.symbols
        or not np.allclose(first.atoms.coords, second.atoms.coords, atol=1e-3)
    ):
        raise WfnError("The two cube files have different grids or molecules.")
    return first, second


def _lowest(cube):
    return float(cube.values.min())


def spacing_text(spacing):
    """'0.20', or '0.20 × 0.21 × 0.20' if the axes differ."""
    return " × ".join(f"{step:.2f}" for step in np.atleast_1d(spacing))
