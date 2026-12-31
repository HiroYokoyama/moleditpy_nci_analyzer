"""Reader for AIMPAC wavefunction files (.wfn, .wfx) and the density they describe.

A .wfn file lists primitive Cartesian Gaussians, so the density and its
derivatives follow directly from it, without contraction or spherical harmonics.
Everything here is in atomic units.
"""

from __future__ import annotations

import itertools
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

BOHR_TO_ANGSTROM = 0.529177210903

#: Powers of x, y, z for the type numbers 1-35, s to g in AIMPAC order. Programs
#: do not agree on h functions, so files with them are refused.
TYPE_POWERS = (
    [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    + [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
    + [(3, 0, 0), (0, 3, 0), (0, 0, 3), (2, 1, 0), (2, 0, 1), (0, 2, 1)]
    + [(1, 2, 0), (1, 0, 2), (0, 1, 2), (1, 1, 1)]
    + [(4, 0, 0), (0, 4, 0), (0, 0, 4), (3, 1, 0), (3, 0, 1), (1, 3, 0)]
    + [(0, 3, 1), (1, 0, 3), (0, 1, 3), (2, 2, 0), (2, 0, 2), (0, 2, 2)]
    + [(2, 1, 1), (1, 2, 1), (1, 1, 2)]
)

#: Fortran leaves out the letter of an exponent with three digits: 0.123-100.
_REAL = re.compile(
    r"[-+]?(?:\d+\.\d*|\.\d+)(?:[DdEe][-+]?\d+|[-+]\d{3}(?![\d.]))?"
)
_CHARGE = re.compile(
    r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[DdEe][-+]?\d+|[-+]\d{3}(?![\d.]))?"
)
_NO_LETTER = re.compile(r"(?<=[\d.])(?=[-+]\d{3}$)")
_HEADER = re.compile(
    r"(\d+)\s+MOL(?:ECULAR)?\s+ORBITALS?\s+(\d+)\s+PRIMITIVES?\s+(\d+)\s+NUCLEI",
    re.IGNORECASE,
)
_ATOM = re.compile(
    r"^\s*([^\s(]+(?:\s+\d+)?)\s*\(\s*(?:CENTRE|CENTER)\s*(?:\d+|\*+)\s*\)(.*)$",
    re.IGNORECASE,
)
_MO_HEADER = re.compile(r"^\s*(?:MO|NO)(?:\s|\d|\*)", re.IGNORECASE)
_ENERGY = re.compile(r"ORB\.?\s*ENERGY\s*=\s*(\S+)", re.IGNORECASE)
_OCCUPATION = re.compile(r"OCC\.?\s*NO\.?\s*=\s*(\S+)", re.IGNORECASE)

_ELEMENTS = (
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si",
    "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni",
    "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo",
    "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po",
    "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)  # fmt: skip
_ELEMENT_NAMES = {
    "hydrogen": "H", "deuterium": "D", "tritium": "T", "helium": "He",
    "lithium": "Li", "beryllium": "Be", "boron": "B", "carbon": "C",
    "nitrogen": "N", "oxygen": "O", "fluorine": "F", "neon": "Ne",
    "sodium": "Na", "magnesium": "Mg", "aluminium": "Al", "aluminum": "Al",
    "silicon": "Si", "phosphorus": "P", "sulfur": "S", "sulphur": "S",
    "chlorine": "Cl", "argon": "Ar", "potassium": "K", "calcium": "Ca",
    "scandium": "Sc", "titanium": "Ti", "vanadium": "V", "chromium": "Cr",
    "manganese": "Mn", "iron": "Fe", "cobalt": "Co", "nickel": "Ni",
    "copper": "Cu", "zinc": "Zn", "gallium": "Ga", "germanium": "Ge",
    "arsenic": "As", "selenium": "Se", "bromine": "Br", "krypton": "Kr",
    "rubidium": "Rb", "strontium": "Sr", "yttrium": "Y", "zirconium": "Zr",
    "niobium": "Nb", "molybdenum": "Mo", "technetium": "Tc", "ruthenium": "Ru",
    "rhodium": "Rh", "palladium": "Pd", "silver": "Ag", "cadmium": "Cd",
    "indium": "In", "tin": "Sn", "antimony": "Sb", "tellurium": "Te",
    "iodine": "I", "xenon": "Xe", "cesium": "Cs", "caesium": "Cs",
    "barium": "Ba", "lanthanum": "La", "cerium": "Ce", "praseodymium": "Pr",
    "neodymium": "Nd", "promethium": "Pm", "samarium": "Sm", "europium": "Eu",
    "gadolinium": "Gd", "terbium": "Tb", "dysprosium": "Dy", "holmium": "Ho",
    "erbium": "Er", "thulium": "Tm", "ytterbium": "Yb", "lutetium": "Lu",
    "hafnium": "Hf", "tantalum": "Ta", "tungsten": "W", "rhenium": "Re",
    "osmium": "Os", "iridium": "Ir", "platinum": "Pt", "gold": "Au",
    "mercury": "Hg", "thallium": "Tl", "lead": "Pb", "bismuth": "Bi",
    "polonium": "Po", "astatine": "At", "radon": "Rn", "francium": "Fr",
    "radium": "Ra", "actinium": "Ac", "thorium": "Th", "protactinium": "Pa",
    "uranium": "U", "neptunium": "Np", "plutonium": "Pu", "americium": "Am",
    "curium": "Cm", "berkelium": "Bk", "californium": "Cf", "einsteinium": "Es",
    "fermium": "Fm", "mendelevium": "Md", "nobelium": "No", "lawrencium": "Lr",
    "rutherfordium": "Rf", "dubnium": "Db", "seaborgium": "Sg", "bohrium": "Bh",
    "hassium": "Hs", "meitnerium": "Mt", "darmstadtium": "Ds", "roentgenium": "Rg",
    "copernicium": "Cn", "nihonium": "Nh", "flerovium": "Fl", "moscovium": "Mc",
    "livermorium": "Lv", "tennessine": "Ts", "oganesson": "Og",
}  # fmt: skip

#: Exponents beyond this contribute less than 1e-17 and are not evaluated.
_EXPONENT_CUTOFF = 40.0
#: Orders of the derivatives in x, y, z: value, first and second derivatives.
_DERIVATIVE_ORDERS = [
    (0, 0, 0),
    *[(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    *[(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)],
]
#: Below this share of Z^3 the density at a nucleus lacks the 1s electrons.
_CORE_SHARE = 0.05
#: Nuclei at which missing_cores() evaluates the density together.
_NUCLEI = 32
#: Natural occupations of relaxed densities can be slightly negative.
_LOWEST_OCCUPATION = -0.1
#: Elements for which a charge of 1 or 2 is that of the whole nucleus.
_NO_CORE = ("H", "D", "T", "He")
#: Numbers of electrons that effective core potentials usually replace.
_ECP_CORES = (10, 18, 28, 36, 46, 54, 60, 68, 78)


#: Threshold above which exp(-alpha * r^2) underflows to 0.0 in float64.
_UNDERFLOW_EXPONENT = 750.0


class WfnError(ValueError):
    """The file is not a wavefunction file this reader can use."""


def _number(text):
    return float(_NO_LETTER.sub("E", text.replace("D", "E").replace("d", "e")))


def _split_fused_float_token(word):
    """Split a whitespace token of sign-delimited fused floats, or raise ValueError.

    Only splits when every piece after the first begins with an explicit '+' or '-'
    sign and the entire token is consumed, preventing silent loss of NaN/***/garbage
    or ambiguous digit splitting between unsigned positive floats.
    """
    parts = []
    pos = 0
    end = len(word)
    while pos < end:
        if pos > 0 and word[pos] not in "+-":
            raise ValueError(f"Unparseable float token: {word!r}")
        match = _CHARGE.match(word, pos)
        if match is None:
            raise ValueError(f"Unparseable float token: {word!r}")
        parts.append(_number(match.group(0)))
        pos = match.end()
    if not parts:
        raise ValueError(f"Unparseable float token: {word!r}")
    return parts


def _parse_floats(text):
    """Parse whitespace- and sign-fused floating-point numbers strictly."""
    values = []
    for word in text.split():
        try:
            values.append(_number(word))
        except ValueError:
            values.extend(_split_fused_float_token(word))
    return values


def _symbol(name, charge=0.0, number=0):
    """Canonical element symbol from an atomic number, full name or atom label."""
    if 1 <= number < len(_ELEMENTS):
        return _ELEMENTS[number]
    match = re.search(r"[A-Za-z]+", name)
    if not match:
        z = round(charge)
        return (
            _ELEMENTS[z] if 1 <= z < len(_ELEMENTS) and abs(charge - z) < 1e-3 else ""
        )
    word = match.group(0)
    known = _ELEMENT_NAMES.get(word.lower())
    if known:
        return known
    if charge <= 0:
        return word.capitalize()
    two, one = word[:2].capitalize(), word[:1].upper()
    z = round(charge)
    z_sym = _ELEMENTS[z] if 1 <= z < len(_ELEMENTS) and abs(charge - z) < 1e-3 else ""
    if z == 1 and abs(charge - 1.0) < 1e-3 and one in ("H", "D", "T") and two != "He":
        return one
    if z_sym:
        if two == z_sym:
            return two
        if one == z_sym and not (len(word) == 2 and word == two):
            return one
    if two in _ELEMENTS[1:]:
        return two
    if one in ("D", "T") or one in _ELEMENTS[1:]:
        return one
    return word.capitalize()


def _ecp_symbol(name, charge):
    """The element of a two-letter label if the charge is what a usual ECP leaves of it.

    GAMESS writes labels in capitals. BI with charge 5 is then bismuth without 78 core
    electrons, though the charge alone fits boron.
    """
    match = re.search(r"[A-Za-z]+", name)
    symbol = match.group(0).capitalize() if match else ""
    if len(symbol) != 2 or symbol not in _ELEMENTS:
        return None
    return symbol if _ELEMENTS.index(symbol) - charge in _ECP_CORES else None


def _split_coords(place):
    decimals = re.search(r"\.(\d+)\s*$", place)
    found = []
    if decimals:
        found = re.findall(rf"[-+]?\d*\.\d{{{len(decimals.group(1))}}}", place)
    if "".join(found) != "".join(place.split()):  # exponents, or uneven decimals
        try:
            return [str(v) for v in _parse_floats(place)]
        except ValueError:
            return []
    return found


def _atom_values(text):
    """The coordinates and the charge behind the centre number of an atom line.

    From 100 bohr on, a coordinate fills its F12.8 column and touches the last one, so
    the numbers are told apart by their decimals, as many as the last one has.
    """
    place, _, charge = text.upper().partition("CHARGE")
    if charge:
        found = _split_coords(place)
        tail = _CHARGE.findall(charge)
    else:
        tokens = place.rsplit(None, 1)
        if len(tokens) == 2 and _CHARGE.fullmatch(tokens[1]):
            found = _split_coords(tokens[0])
            tail = [tokens[1]]
            if len(found) != 3:
                found = _split_coords(place)
                tail = []
        else:
            found = _split_coords(place)
            tail = []
    values = [_number(word) for word in found + tail[:1]]
    return values if len(values) == 4 else None


def _assignment_body(line):
    stripped = line.rstrip("\r\n")
    if len(stripped) >= 20 and stripped[18:20] == "  ":
        return stripped[20:]
    match = re.match(
        r"^\s*(?:CENTRE|CENTER|TYPE)\s+ASSIGNMENTS\s{0,2}", stripped, re.IGNORECASE
    )
    if match:
        return stripped[match.end() :]
    return stripped[20:]


def _integers(lines, count, highest):
    """The integers of an ASSIGNMENTS block; large ones touch in the I3 columns."""
    bodies = [_assignment_body(line) for line in lines]
    values = " ".join(bodies).split()
    try:
        numbers = [int(value) for value in values]
    except ValueError:
        numbers = []
    if len(numbers) != count or max(numbers, default=0) > highest:
        values = [
            body[k : k + 3] for body in bodies for k in range(0, len(body.rstrip()), 3)
        ]
        try:
            numbers = [int(value) for value in values]
        except ValueError as exc:
            raise WfnError("An assignment block of the file cannot be read.") from exc
    if not numbers or len(numbers) != count or min(numbers) < 1 or max(numbers) > highest:
        raise WfnError("An assignment block does not match the header of the file.")
    return np.array(numbers)


class Wavefunction:
    """Primitive Gaussians, occupied orbitals and nuclei of one calculation."""

    def __init__(
        self, symbols, coords, charges, centers, types, exponents, coefficients, occ
    ):
        self.symbols = list(symbols)
        self.coords = np.asarray(coords, dtype=float).reshape(-1, 3)
        self.charges = np.asarray(charges, dtype=float)
        self.centers = np.asarray(centers, dtype=int)  # zero-based
        self.exponents = np.asarray(exponents, dtype=float)
        self.powers = np.array(
            [TYPE_POWERS[t - 1] for t in types], dtype=int
        ).reshape(-1, 3)
        self.occupations = np.asarray(occ, dtype=float)
        self.coefficients = np.asarray(coefficients, dtype=float).reshape(
            len(self.occupations), len(self.exponents)
        )  # (orbital, primitive)
        self.title = ""
        self.energies = None  # of the orbitals, if the file has them
        self.spins = None  # "a", "b", "ab" or "?" for each orbital, if in the file
        self.alpha_electrons = None
        self.beta_electrons = None
        self.multiplicity = None
        # Density of the electrons that an effective core potential replaces:
        # sum of c exp(-a r^2) around the given atoms.
        self.core_centers = np.zeros(0, dtype=int)
        self.core_exponents = np.zeros(0)
        self.core_coefficients = np.zeros(0)
        self.before_chunk = None  # called often in a long evaluation; may raise

    @property
    def electrons(self):
        """Number of electrons according to the occupations."""
        return float(self.occupations.sum())

    @property
    def all_electrons(self):
        """The same with the core electrons that the file gives as a density."""
        cores = self.core_coefficients * (np.pi / self.core_exponents) ** 1.5
        return self.electrons + float(cores.sum())

    def _orbital_overlap(self, first, second):
        """Exact overlap <phi_first | phi_second> by 5-point Gauss-Hermite quadrature."""
        nodes, weights = np.polynomial.hermite.hermgauss(5)
        a, coords, powers = self.exponents, self.coords[self.centers], self.powers
        gamma = a[:, None] + a[None, :]
        scale = 1.0 / np.sqrt(gamma)
        apart = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2)
        integral = np.exp(-a[:, None] * a[None, :] / gamma * apart) * scale**3
        center = (
            a[:, None, None] * coords[:, None, :]
            + a[None, :, None] * coords[None, :, :]
        ) / gamma[:, :, None]
        for axis in range(3):
            x = center[:, :, axis, None] + scale[:, :, None] * nodes[None, None, :]
            left = (x - coords[:, None, axis, None]) ** powers[:, None, axis, None]
            right = (x - coords[None, :, axis, None]) ** powers[None, :, axis, None]
            integral = integral * ((left * right) @ weights)
        return float(self.coefficients[first] @ integral @ self.coefficients[second])

    def spin_occupations(self):
        """Occupations of the orbitals by alpha and by beta electrons, or None.

        A .wfn file does not name the spin. Without doubly occupied orbitals it lists
        the alpha orbitals first, so the energy falls once where the beta ones begin.
        Relaxed densities of correlated methods have slightly negative natural
        occupations; they are accepted if the file states the spins and both numbers
        of electrons.
        """
        occ = self.occupations
        stated = None not in (self.spins, self.alpha_electrons, self.beta_electrons)
        if occ.min(initial=0) < (_LOWEST_OCCUPATION if stated else -1e-6):
            return None
        full = np.abs(occ) > 1e-6  # empty orbitals say nothing about the spins

        def _matches_metadata(alpha, beta):
            if (
                self.alpha_electrons is not None
                and abs(alpha.sum() - self.alpha_electrons) > 1e-2
            ):
                return False
            if (
                self.beta_electrons is not None
                and abs(beta.sum() - self.beta_electrons) > 1e-2
            ):
                return False
            return not (
                self.multiplicity is not None
                and abs(abs(alpha.sum() - beta.sum()) + 1 - self.multiplicity) > 1e-2
            )

        if self.spins is not None:
            full_spins = np.asarray(self.spins)[full]
            if "?" in full_spins:
                return None
            if len(full_spins) and all(s == "ab" for s in full_spins):
                if self.multiplicity not in (None, 1):
                    return None
                total = float(occ[full].sum())
                if abs(total - round(total)) < 0.05 and round(total) % 2 == 1:
                    return None
            alpha = occ * np.array(
                [{"a": 1.0, "b": 0.0}.get(s, 0.5) for s in self.spins]
            )
            beta = occ - alpha
            return (alpha, beta) if _matches_metadata(alpha, beta) else None
        if occ.max(initial=0) > 1 + 1e-6:
            if not np.isin(np.round(occ[full], 5), (1.0, 2.0)).all():
                return None
            single = np.abs(occ - 1) < 1e-5
            if (
                self.multiplicity is not None
                and int(single.sum()) + 1 != self.multiplicity
            ):
                return None
            alpha = np.where(single, occ, occ / 2)
            beta = occ - alpha
            if _matches_metadata(alpha, beta):
                return alpha, beta
            if (
                self.alpha_electrons is not None
                and self.beta_electrons is not None
                and _matches_metadata(beta, alpha)
            ):
                return beta, alpha
            return None
        if not np.allclose(occ[full], 1, atol=1e-5):
            return None
        if (
            self.alpha_electrons is not None
            and self.beta_electrons is not None
        ):
            zeros = np.zeros_like(occ)
            if abs(self.beta_electrons) <= 1e-2 and _matches_metadata(occ, zeros):
                return occ.copy(), zeros
            if abs(self.alpha_electrons) <= 1e-2 and _matches_metadata(zeros, occ):
                return zeros, occ.copy()
        if self.energies is None:
            return None
        falls = np.flatnonzero(np.diff(self.energies[full]) < -1e-4)
        if len(falls) == 0 and full.sum() == 2:
            first, second = np.flatnonzero(full)
            if (
                abs(self.energies[first] - self.energies[second]) <= 1e-4
                and abs(self._orbital_overlap(first, second)) > 1e-4
            ):
                falls = np.array([0])
        if len(falls) > 1 or (len(falls) == 0 and full.sum() > 1):
            return None
        alpha_mask = np.cumsum(full) <= (falls[0] if len(falls) else 0) + 1
        alpha, beta = occ * alpha_mask, occ * ~alpha_mask
        return (alpha, beta) if _matches_metadata(alpha, beta) else None

    def missing_cores(self):
        """Indices of the atoms whose core electrons are not in the file (ECP)."""
        # Not through density(), whose hook belongs to a running calculation.
        rho = np.empty(len(self.coords))
        for start in range(0, len(rho), _NUCLEI):  # all at once can take gigabytes
            part = slice(start, start + _NUCLEI)
            phi = self._orbitals(self.coords[part], 0)[0]
            rho[part] = (phi * phi) @ self.occupations
            rho[part] += self._core(self.coords[part])[0]
        # The charge of the file is that of the ion without the replaced electrons. The
        # orbitals left on Gd, for one, reach 5 % of its cube, so the element counts.
        numbers = [
            _ELEMENTS.index(symbol) if symbol in _ELEMENTS else 0
            for symbol in self.symbols
        ]
        full = np.maximum(self.charges, numbers)
        return [
            k
            for k, (symbol, charge, r, z) in enumerate(
                zip(self.symbols, self.charges, rho, full)
            )
            if (charge > 2 and r < _CORE_SHARE * z**3)
            or (
                0 < charge <= 2
                and symbol not in _NO_CORE
                and k not in self.core_centers
            )
        ]

    def _orbitals(self, points, order):
        """Orbital values and derivatives: list of arrays (point, orbital).

        order 0: [phi]; 1: + x, y, z; 2: + xx, yy, zz, xy, xz, yz.
        """
        delta = points[:, None, :] - self.coords[None, :, :]
        with np.errstate(over="ignore"):
            r2_atoms = (delta**2).sum(axis=2)
        nearest = r2_atoms.min(axis=0)
        used = np.flatnonzero(self.exponents * nearest[self.centers] < _EXPONENT_CUTOFF)
        delta = delta[:, self.centers[used], :]
        alpha = self.exponents[used]
        powers = self.powers[used]
        with np.errstate(over="ignore", invalid="ignore"):
            exponent = alpha * r2_atoms[:, self.centers[used]]
        active = exponent < _UNDERFLOW_EXPONENT
        gauss = np.where(active, np.exp(-np.where(active, exponent, 0.0)), 0.0)
        factor = []  # per axis: value and derivatives of x^l, with those of the Gaussian
        for axis in range(3):
            x = np.where(active, delta[:, :, axis], 0.0)
            power = powers[:, axis]
            table = [np.ones_like(x)]
            for _ in range(power.max(initial=0) + order):
                table.append(table[-1] * x)
            table = np.stack(table)
            column = np.arange(len(used))

            def monomial(shift, power=power, table=table, column=column):
                return table[np.maximum(power + shift, 0), :, column].T

            value = monomial(0)
            terms = [value]
            if order >= 1:
                terms.append(power * monomial(-1) - 2 * alpha * monomial(1))
            if order >= 2:
                terms.append(
                    power * (power - 1) * monomial(-2)
                    - 2 * alpha * (2 * power + 1) * value
                    + 4 * alpha**2 * monomial(2)
                )
            factor.append(terms)
        matrix = self.coefficients[:, used].T
        return [
            (gauss * factor[0][a] * factor[1][b] * factor[2][c]) @ matrix
            for a, b, c in _DERIVATIVE_ORDERS[: (1, 4, 10)[order]]
        ]

    def block_orbitals(self, x, y, z, order):
        """As _orbitals at the points of a small grid, x running slowest, z fastest.

        A primitive is a product of one function of each axis, so the exponentials
        are needed only along the axes. This is several times faster.
        """
        if self.before_chunk is not None:
            self.before_chunk()
        axes = [np.asarray(axis, dtype=float) for axis in (x, y, z)]
        nearest = np.zeros(len(self.coords))
        for axis, center in zip(axes, self.coords.T):
            outside = np.maximum(axis.min() - center, center - axis.max())
            nearest += np.maximum(outside, 0.0) ** 2
        used = np.flatnonzero(self.exponents * nearest[self.centers] < _EXPONENT_CUTOFF)
        alpha = self.exponents[used]
        factor = []  # per axis: value and derivatives, shape (point, primitive)
        for axis, center, power in zip(
            axes, self.coords[self.centers[used]].T, self.powers[used].T
        ):
            delta = axis[:, None] - center
            with np.errstate(over="ignore"):
                exponent = np.minimum(alpha * delta**2, _UNDERFLOW_EXPONENT)
            gauss = np.exp(-exponent)
            table = [gauss]
            for _ in range(power.max(initial=0) + order):
                table.append(table[-1] * delta)
            table = np.stack(table)
            column = np.arange(len(used))

            def monomial(shift, power=power, table=table, column=column):
                return table[np.maximum(power + shift, 0), :, column].T

            value = monomial(0)
            terms = [value]
            if order >= 1:
                terms.append(power * monomial(-1) - 2 * alpha * monomial(1))
            if order >= 2:
                terms.append(
                    power * (power - 1) * monomial(-2)
                    - 2 * alpha * (2 * power + 1) * value
                    + 4 * alpha**2 * monomial(2)
                )
            factor.append(terms)
        matrix = self.coefficients[:, used].T
        shape = (len(axes[0]) * len(axes[1]) * len(axes[2]), len(used))
        planes, out = {}, []
        for a, b, c in _DERIVATIVE_ORDERS[: (1, 4, 10)[order]]:
            if (a, b) not in planes:
                planes[a, b] = factor[0][a][:, None, None] * factor[1][b][:, None]
            out.append((planes[a, b] * factor[2][c]).reshape(shape) @ matrix)
        return out

    def block_density(self, x, y, z):
        """Electron density at the points of a small grid, as from density()."""
        phi = self.block_orbitals(x, y, z, 0)[0]
        return (phi**2) @ self.occupations + self._core(block_points(x, y, z))[0]

    def block_derivatives(self, x, y, z):
        """As derivatives() at the points of a small grid."""
        return self._combine(self.block_orbitals(x, y, z, 2), block_points(x, y, z))

    def _chunks(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        size = max(1, 2_000_000 // max(1, len(self.exponents)))
        for k in range(0, len(points), size):
            if self.before_chunk is not None:
                self.before_chunk()
            yield points[k : k + size]

    def _core(self, points):
        """Density, gradient and Hessian of the replaced core electrons."""
        delta = points[:, None, :] - self.coords[self.core_centers][None]
        a = self.core_exponents
        with np.errstate(over="ignore", invalid="ignore"):
            exponent = a * (delta**2).sum(axis=2)
        active = exponent < _UNDERFLOW_EXPONENT
        delta_safe = np.where(active[:, :, None], delta, 0.0)
        value = np.where(
            active, self.core_coefficients * np.exp(-np.where(active, exponent, 0.0)), 0.0
        )
        hessian = 4 * np.einsum("nk,nki,nkj->nij", value * a * a, delta_safe, delta_safe)
        hessian -= 2 * (value @ a)[:, None, None] * np.eye(3)
        return (
            value.sum(axis=1),
            -2 * np.einsum("nk,nki->ni", value * a, delta_safe),
            hessian,
        )

    def core_derivatives(self, points):
        """EDF core density (N,), gradient (N, 3) and Hessian (N, 3, 3)."""
        out = [[], [], []]
        for part in self._chunks(points):
            core = self._core(part)
            for slot, arr in zip(out, core):
                slot.append(arr)
        if not out[0]:
            return np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3, 3))
        return tuple(np.concatenate(part) for part in out)

    def values(self, points):
        """Density (N,), Laplacian of the orbital part (N,), orbitals (N, orbital)."""
        out = [[], [], []]
        for part in self._chunks(points):
            phi, first, curve = self._fast_terms(part, True)
            out[0].append((phi * phi) @ self.occupations + self._core(part)[0])
            curve = 2 * (sum(d * d for d in first) + phi * curve) @ self.occupations
            out[1].append(curve)
            out[2].append(phi)
        if not out[0]:
            return (
                np.zeros(0),
                np.zeros(0),
                np.zeros((0, len(self.occupations))),
            )
        return tuple(np.concatenate(part) for part in out)

    def _fast_terms(self, points, curved):
        """Orbitals, their three first derivatives and, if *curved*, their Laplacians.

        As _orbitals, but every Gaussian of a shell is calculated only once, and there
        is one array for the Laplacian instead of six.
        """
        delta = points[:, None, :] - self.coords[None, :, :]
        with np.errstate(over="ignore"):
            square = (delta**2).sum(axis=2)
        nearest = square.min(axis=0)
        used = np.flatnonzero(self.exponents * nearest[self.centers] < _EXPONENT_CUTOFF)
        center, alpha, power = (
            self.centers[used],
            self.exponents[used],
            self.powers[used],
        )
        shells, shell = np.unique(
            np.stack([center, alpha]), axis=1, return_inverse=True
        )
        far = square[:, shells[0].astype(int)]
        with np.errstate(over="ignore", invalid="ignore"):
            shell_exp = shells[1] * far
        gauss = np.where(
            shell_exp < _UNDERFLOW_EXPONENT,
            np.exp(-np.where(shell_exp < _UNDERFLOW_EXPONENT, shell_exp, 0.0)),
            0.0,
        )[:, shell.ravel()]
        min_alpha = np.full(len(self.coords), np.inf)
        if len(used):
            np.minimum.at(min_alpha, center, alpha)
        with np.errstate(over="ignore", invalid="ignore"):
            atom_active = (min_alpha[None, :] * square) < _UNDERFLOW_EXPONENT
        delta = np.where(atom_active[:, :, None], delta, 0.0)
        square = np.where(atom_active, square, 0.0)
        matrix = self.coefficients[:, used].T
        highest = power.max(initial=0)
        table = np.ones((highest + 1, *delta.shape))  # power, point, atom, axis
        for n in range(1, highest + 1):
            table[n] = table[n - 1] * delta

        def monomial(powers, rows):
            out = gauss[:, rows]
            for axis in range(3):
                some = np.flatnonzero(powers[:, axis])
                if len(some):
                    columns = powers[some, axis], center[rows[some]]
                    out[:, some] *= table[columns[0], :, columns[1], axis].T
            return out

        value = monomial(power, np.arange(len(used)))
        slope = value * (-2 * alpha)
        # x - X is the same for all primitives of an atom, so one product serves all axes.
        atoms = [np.flatnonzero(center == c) for c in np.unique(center)]
        slopes = [(center[own[0]], slope[:, own] @ matrix[own]) for own in atoms]
        first = []
        for axis in range(3):
            total = np.zeros((len(points), matrix.shape[1]))
            for atom, product in slopes:
                total += product * delta[:, atom, axis, None]
            rows = np.flatnonzero(power[:, axis] > 0)
            if len(rows):
                lower = power[rows].copy()
                lower[:, axis] -= 1
                total += monomial(lower, rows) @ (
                    matrix[rows] * power[rows, axis, None]
                )
            first.append(total)
        if not curved:
            return value @ matrix, first, None
        degree = 2 * power.sum(axis=1) + 3
        curve = slope @ (matrix * degree[:, None])
        for own in atoms:
            product = slope[:, own] @ (matrix[own] * (-2 * alpha[own, None]))
            curve += product * square[:, center[own[0]], None]
        for axis in range(3):
            n = power[:, axis]
            rows = np.flatnonzero(n > 1)
            if len(rows):
                lower = power[rows].copy()
                lower[:, axis] -= 2
                factor = (n[rows] * (n[rows] - 1))[:, None]
                curve += monomial(lower, rows) @ (matrix[rows] * factor)
        return value @ matrix, first, curve

    def density(self, points):
        """Electron density at *points*, shape (N,)."""
        parts = [
            (self._orbitals(part, 0)[0] ** 2) @ self.occupations + self._core(part)[0]
            for part in self._chunks(points)
        ]
        return np.concatenate(parts) if parts else np.zeros(0)

    def gradient(self, points):
        """Density (N,) and its gradient (N, 3)."""
        rho, grad = [], []
        for part in self._chunks(points):
            phi, first, _ = self._fast_terms(part, False)
            weighted = phi * self.occupations
            core = self._core(part)
            rho.append((weighted * phi).sum(axis=1) + core[0])
            grad.append(
                np.stack([2 * (weighted * d).sum(axis=1) for d in first], axis=1)
                + core[1]
            )
        if not rho:
            return np.zeros(0), np.zeros((0, 3))
        return np.concatenate(rho), np.concatenate(grad)

    def _combine(self, orbitals, points):
        """The results of derivatives() from the orbitals at *points*."""
        occ = self.occupations
        phi, first, second = orbitals[0], orbitals[1:4], orbitals[4:]
        weighted = phi * occ
        hessian = np.empty((len(points), 3, 3))
        for (i, j), dd in zip([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)], second):
            value = 2 * ((first[i] * occ * first[j]) + weighted * dd).sum(axis=1)
            hessian[:, i, j] = hessian[:, j, i] = value
        core = self._core(points)
        return (
            (weighted * phi).sum(axis=1) + core[0],
            np.stack([2 * (weighted * d).sum(axis=1) for d in first], axis=1) + core[1],
            hessian + core[2],
            0.5 * sum((d * d) @ occ for d in first),
        )

    def derivatives(self, points):
        """Density (N,), gradient (N, 3), Hessian (N, 3, 3) and kinetic energy G (N,)."""
        out = [[], [], [], []]
        for part in self._chunks(points):
            for slot, arr in zip(out, self._combine(self._orbitals(part, 2), part)):
                slot.append(arr)
        if not out[0]:
            return (
                np.zeros(0),
                np.zeros((0, 3)),
                np.zeros((0, 3, 3)),
                np.zeros(0),
            )
        return tuple(np.concatenate(part) for part in out)


def block_points(x, y, z):
    """The points of a grid with these axes, shape (N, 3), z running fastest."""
    return np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1).reshape(-1, 3)


def grid_blocks(shape, size=8):
    """Slices that divide a grid of *shape* into cubes of up to *size* points a side.

    The points of a cube are close together, so most primitives are negligible there.
    """
    starts = [range(0, n, size) for n in shape]
    return [
        tuple(slice(k, min(k + size, n)) for k, n in zip(corner, shape))
        for corner in itertools.product(*starts)
    ]


def evaluate_blocks(shape, job, progress=None, cancelled=None, workers=None):
    """Call *job* with the slices of each block of a grid of *shape*, in threads.

    *progress* receives the finished fraction. Returns False if *cancelled* returned
    True or a job returned False, and True otherwise.
    """

    def run(column):
        for block in grid_blocks(shape[2:]):
            if cancelled is not None and cancelled():
                return False
            if job((*column, *block)) is False:
                return False
        return True

    columns = grid_blocks(shape[:2])
    # More threads than four gain nothing: the memory is the limit.
    pool = ThreadPoolExecutor(workers or min(4, os.cpu_count() or 1))
    completed = False
    try:
        futures = [pool.submit(run, column) for column in columns]
        for done, future in enumerate(futures, 1):
            if not future.result() or (cancelled is not None and cancelled()):
                return False
            if progress is not None:
                progress(done / len(columns))
        completed = True
        return True
    finally:
        # A cancelled calculation does not wait for the blocks that are running.
        pool.shutdown(wait=completed, cancel_futures=not completed)


def parse_wfn(text):
    """The Wavefunction described by the text of a .wfn file."""
    text = text.lstrip("\ufeff")
    lines = text.splitlines()
    start, header = next(
        (
            (k, m)
            for k, m in ((k, _HEADER.search(x)) for k, x in enumerate(lines[:5]))
            if m
        ),
        (None, None),
    )
    if header is None:
        raise WfnError("This is not a .wfn file: its header line is missing.")
    if re.match(r"\s*SLATER", lines[start], re.IGNORECASE):
        raise WfnError("Wavefunction files with Slater functions are not supported.")
    n_orbitals, n_primitives, n_nuclei = map(int, header.groups())
    if n_orbitals < 1 or n_primitives < 1 or n_nuclei < 1:
        raise WfnError("The file header declares no atoms, primitives, or orbitals.")

    labels, symbols, coords, charges = [], [], [], []
    blocks = {"CENTRE": [], "TYPE": [], "EXPONENTS": []}
    orbitals, occupations, energies = [], [], []
    ended = extra = False
    for line in lines[start + 1 :]:
        word = line.split(None, 1)[0].upper() if line.strip() else ""
        if word == "CENTER":
            word = "CENTRE"
        atom = _ATOM.match(line) if len(symbols) < n_nuclei else None
        if atom:
            values = _atom_values(atom.group(2))
            if values is None:
                raise WfnError(f"The line of atom {len(symbols) + 1} cannot be read.")
            labels.append(atom.group(1))
            symbols.append(_symbol(atom.group(1), values[3]))
            coords.append(values[:3])
            charges.append(values[3])
        elif word in blocks:
            # With an effective core potential Gaussian adds a second set of blocks for
            # the core density, but not its coefficients, so it is of no use.
            extra = extra or (word == "CENTRE" and bool(blocks["EXPONENTS"]))
            if not extra:
                blocks[word].append(line)
        elif len(symbols) == n_nuclei and _MO_HEADER.match(line):
            occupation = _OCCUPATION.search(line)
            if not occupation:
                raise WfnError("An orbital of the file has no occupation number.")
            try:
                occ_value = _number(occupation.group(1))
            except ValueError as exc:
                raise WfnError("An orbital occupation cannot be read.") from exc
            if not np.isfinite(occ_value):
                raise WfnError("An orbital occupation is not a finite number.")
            occupations.append(occ_value)
            energy = _ENERGY.search(line)
            if not energy:
                energies.append(np.nan)
            elif set(energy.group(1)) == {"*"}:
                energies.append(-1e30)
            else:
                try:
                    energies.append(_number(energy.group(1)))
                except ValueError as exc:
                    raise WfnError("An orbital energy cannot be read.") from exc
            orbitals.append([])
        elif word in ("END", "ENDDATA"):
            ended = True
            break
        elif orbitals:
            try:
                orbitals[-1].extend(_parse_floats(line))
            except ValueError as exc:
                raise WfnError("An orbital coefficient line cannot be read.") from exc
    if not ended:
        raise WfnError("The file ends early: its END DATA line is missing.")
    if len(symbols) != n_nuclei or len(orbitals) != n_orbitals:
        raise WfnError(
            "The file does not hold the atoms and orbitals its header announces."
        )
    try:
        exponents = [
            v for line in blocks["EXPONENTS"] for v in _parse_floats(line[9:])
        ]
    except ValueError as exc:
        raise WfnError("The primitive exponents of the file cannot be read.") from exc
    if len(exponents) != n_primitives or any(len(o) != n_primitives for o in orbitals):
        raise WfnError(
            "The exponents or coefficients do not match the header of the file."
        )
    if (
        not np.isfinite(coords).all()
        or not np.isfinite(charges).all()
        or not np.isfinite(exponents).all()
        or not np.isfinite(orbitals).all()
    ):
        raise WfnError("The file holds coordinates, exponents, or coefficients that are not finite.")
    if (np.asarray(exponents) <= 0).any():
        raise WfnError("The file holds non-positive primitive exponents.")
    centers = _integers(blocks["CENTRE"], n_primitives, n_nuclei)
    types = _integers(blocks["TYPE"], n_primitives, 999)
    if types.max() > len(TYPE_POWERS):
        raise WfnError("The file has functions beyond g, which are not supported.")
    wfn = Wavefunction(
        symbols, coords, charges, centers - 1, types, exponents, orbitals, occupations
    )
    wfn.title = lines[0].strip() if start else ""
    heavy = [_ecp_symbol(name, charge) for name, charge in zip(labels, charges)]
    if any(two and two != one for two, one in zip(heavy, symbols)):
        for k in wfn.missing_cores():
            wfn.symbols[k] = heavy[k] or wfn.symbols[k]
    if np.isfinite(energies).all() and any(e > -1e29 for e in energies):
        wfn.energies = np.array(energies)
    return wfn


class _Sections:
    """The sections of a .wfx file, each from <Name> to </Name>.

    ORCA writes some closing tags behind the last numbers of the section.
    """

    def __init__(self, text):
        text = text.lstrip("\ufeff")
        self.found = {}
        for name, body in re.findall(
            r"(?:^|(?<=>))[ \t]*<([^/<>\n]+?)>[ \t]*\n?(.*?)</[ \t]*\1[ \t]*>",
            text,
            re.DOTALL | re.MULTILINE | re.IGNORECASE,
        ):
            self.found.setdefault(name.strip().lower(), []).append(body)

    def words(self, name, kind=float, count=None):
        bodies = self.found.get(name.lower())
        if not bodies:
            raise WfnError(f"The file has no section <{name}>.")
        try:
            if kind is float:
                values = _parse_floats(bodies[0])
            else:
                values = [kind(word) for word in bodies[0].split()]
        except ValueError as exc:
            raise WfnError(f"The section <{name}> cannot be read.") from exc
        if count is not None and len(values) != count:
            raise WfnError(f"The section <{name}> does not hold {count} values.")
        if kind is float and not np.isfinite(values).all():
            raise WfnError(f"The section <{name}> holds values that are no numbers.")
        return np.array(values)


def parse_wfx(text):
    """The Wavefunction described by the text of a .wfx file."""
    sections = _Sections(text)
    n_nuclei, n_primitives, n_orbitals = (
        int(sections.words(f"Number of {what}", int, 1)[0])
        for what in ("Nuclei", "Primitives", "Occupied Molecular Orbitals")
    )
    if n_nuclei < 1 or n_primitives < 1 or n_orbitals < 1:
        raise WfnError("The file declares no atoms, primitives, or orbitals.")
    keywords = [re.sub(r"[^A-Za-z]", "", w).upper() for w in sections.words("Keywords", str)]
    if "GTO" not in keywords:
        raise WfnError("Only .wfx files with Gaussian functions are supported.")
    name_bodies = sections.found.get("nuclear names")
    if not name_bodies:
        raise WfnError("The file has no section <Nuclear Names>.")
    name_lines = [line.strip() for line in name_bodies[0].splitlines() if line.strip()]
    if len(name_lines) == n_nuclei:
        names = np.array(name_lines)
    else:
        names = sections.words("Nuclear Names", str, n_nuclei)
    charges = sections.words("Nuclear Charges", float, n_nuclei)
    numbers = (
        sections.words("Atomic Numbers", int, n_nuclei)
        if "atomic numbers" in sections.found
        else np.zeros(n_nuclei, dtype=int)
    )
    symbols = [
        _symbol(name, float(charge), int(number))
        for name, charge, number in zip(names, charges, numbers)
    ]
    types = sections.words("Primitive Types", int, n_primitives)
    centers = sections.words("Primitive Centers", int, n_primitives)
    if types.min(initial=1) < 1 or types.max(initial=1) > len(TYPE_POWERS):
        raise WfnError("The file has functions beyond g, which are not supported.")
    exponents = sections.words("Primitive Exponents", float, n_primitives)
    if (exponents <= 0).any():
        raise WfnError("The file holds non-positive primitive exponents.")
    body = sections.found.get("molecular orbital primitive coefficients", [""])[0]
    body = re.sub(
        r"<MO Number>.*?</MO Number>", "", body, flags=re.DOTALL | re.IGNORECASE
    )
    try:
        raw_coeffs = _parse_floats(body)
        coefficients = np.array(raw_coeffs, dtype=float).reshape(n_orbitals, n_primitives)
    except ValueError as exc:
        raise WfnError("The orbital coefficients of the file cannot be read.") from exc
    if not np.isfinite(coefficients).all():
        raise WfnError("The file has orbital coefficients that are no numbers.")
    wfn = Wavefunction(
        symbols,
        sections.words("Nuclear Cartesian Coordinates", float, 3 * n_nuclei),
        charges,
        _atoms(centers, n_nuclei),
        types,
        exponents,
        coefficients,
        sections.words("Molecular Orbital Occupation Numbers", float, n_orbitals),
    )
    wfn.title = " ".join(sections.found.get("title", [""])[0].split())
    if "molecular orbital energies" in sections.found:
        try:
            wfn.energies = sections.words("Molecular Orbital Energies", float, n_orbitals)
        except WfnError:
            pass
    for tag, attr in (
        ("Number of Alpha Electrons", "alpha_electrons"),
        ("Number of Beta Electrons", "beta_electrons"),
    ):
        if tag.lower() in sections.found:
            setattr(wfn, attr, float(sections.words(tag, float, 1)[0]))
    if "electronic spin multiplicity" in sections.found:
        mult_val = float(sections.words("Electronic Spin Multiplicity", float, 1)[0])
        if abs(mult_val - round(mult_val)) > 1e-6:
            raise WfnError("The section <Electronic Spin Multiplicity> cannot be read.")
        wfn.multiplicity = round(mult_val)
    spins = {"alpha": "a", "beta": "b", "alpha and beta": "ab", "unknown": "?"}
    if "molecular orbital spin types" in sections.found:
        lines = sections.found["molecular orbital spin types"][0].splitlines()
        raw_lines = [" ".join(line.lower().split()) for line in lines if line.strip()]
        if len(raw_lines) == n_orbitals:
            wfn.spins = [spins.get(line, "?") for line in raw_lines]
        elif raw_lines:
            wfn.spins = ["?"] * n_orbitals
    cores = [
        _Sections(body)
        for body in sections.found.get("additional electron density function (edf)", [])
    ]
    parts = []
    for core in cores:
        n = int(core.words("Number of EDF Primitives", int, 1)[0])
        if n == 0:
            continue
        # Multiwfn writes 0 instead of 1 for the s functions of its own core densities.
        if not np.isin(core.words("EDF Primitive Types", int, n), (0, 1)).all():
            raise WfnError("The core density of the file has functions other than s.")
        core_exp = core.words("EDF Primitive Exponents", float, n)
        if (core_exp <= 0).any():
            raise WfnError("The core density of the file holds non-positive exponents.")
        parts.append(
            (
                _atoms(core.words("EDF Primitive Centers", int, n), n_nuclei),
                core_exp,
                core.words("EDF Primitive Coefficients", float, n),
            )
        )
    if parts:
        wfn.core_centers, wfn.core_exponents, wfn.core_coefficients = (
            np.concatenate(columns) for columns in zip(*parts)
        )
    return wfn


def _atoms(numbers, n_nuclei):
    if len(numbers) and not 1 <= numbers.min() <= numbers.max() <= n_nuclei:
        raise WfnError("A function of the file belongs to no atom.")
    return numbers - 1


def read_wfn(path):
    """The Wavefunction in the .wfn or .wfx file at *path*."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        text = handle.read().lstrip("\ufeff")
    if re.search(r"^\s*<Number of Nuclei>", text, re.IGNORECASE | re.MULTILINE):
        return parse_wfx(text)
    return parse_wfn(text)
