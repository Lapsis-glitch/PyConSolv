"""Geometry validation for single-metal complexes relaxed with GFN2-xTB."""

from itertools import combinations
from operator import index
import numpy as np
from rdkit.Chem import GetPeriodicTable

COORDINATION = {"tetrahedral": 4, "square-planar": 4, "octahedral": 6}
NONMETALS = {
    1,
    2,
    5,
    6,
    7,
    8,
    9,
    10,
    14,
    15,
    16,
    17,
    18,
    32,
    33,
    34,
    35,
    36,
    51,
    52,
    53,
    54,
    85,
    86,
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _describe(name, xyz, radii, metal, donors, geometry):
    ratio = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1) / (radii[:, None] + radii[None])
    np.fill_diagonal(ratio, np.inf)
    _require(ratio.min() >= 0.60, f"{name}: overlapping atoms")
    sphere = set(np.flatnonzero(ratio[metal] <= 1.25).tolist())
    _require(sphere == set(donors), f"{name}: metal contacts {sorted(sphere)} differ from donors")
    ligand = np.delete(np.delete(ratio, metal, 0), metal, 1)
    _require(not ((ligand > 1.20) & (ligand < 1.30)).any(), f"{name}: ambiguous ligand bond")
    u = xyz[donors] - xyz[metal]
    u /= np.linalg.norm(u, axis=1)[:, None]
    pairs = list(combinations(range(len(donors)), 2))
    angle = {p: np.degrees(np.arccos(np.clip(u[p[0]] @ u[p[1]], -1, 1))) for p in pairs}
    trans, signs = set(), {}
    if geometry == "tetrahedral":
        _require(all(65 <= a <= 140 for a in angle.values()), f"{name}: not clearly tetrahedral")
    else:
        trans = {p for p in pairs if angle[p] >= 145}
        _require(
            all(p in trans or 55 <= angle[p] <= 125 for p in pairs), f"{name}: ambiguous cis/trans"
        )
        _require(
            sorted(i for p in trans for i in p) == list(range(len(donors))),
            f"{name}: each donor needs exactly one trans partner",
        )
    if geometry == "square-planar":
        normal = np.linalg.svd(u)[2][-1]
        _require(np.abs(u @ normal).max() <= 0.30, f"{name}: not clearly planar")
    else:  # Triples containing a trans pair are nearly coplanar, so their sign is noise.
        for t in combinations(range(len(donors)), 3):
            if not trans.intersection(combinations(t, 2)):
                volume = np.linalg.det(u[list(t)])
                _require(abs(volume) >= 0.20, f"{name}: ambiguous handedness for triple {t}")
                signs[t] = 1 if volume > 0 else -1
    if geometry == "tetrahedral":  # Alternating signs mean the donors enclose the metal.
        s = list(signs.values())
        _require(s[0] == -s[1] == s[2] == -s[3], f"{name}: donors do not enclose the metal")
    return ligand <= 1.20, trans, signs


def check_complex(elements, initial, final, metal, donors, geometry):
    """Return True if final keeps initial's coordination geometry, else raise ValueError.

    elements: symbols; initial/final: (N, 3) angstrom in the same atom order; indices zero-based.
    Limits: cutoffs are heuristic. Charge, spin, closed-shell state, convergence, energy and ligand
    stereocentres are NOT checked. Eta-bonded and strongly distorted complexes are rejected, as are
    some tight chelates. Labels are literal: swapping equivalent donors counts as a change. Square
    planes have no triple handedness, so only cis/trans is compared. Sb, Ge, Te count as nonmetals.
    """
    try:
        _require(not isinstance(elements, str), "elements must be a sequence of symbols")
        table = GetPeriodicTable()
        z = [table.GetAtomicNumber(e) for e in elements]
        radii = np.array([table.GetRcovalent(n) for n in z], dtype=float)
        start, end = np.array(initial, dtype=float), np.array(final, dtype=float)
        _require(
            not any(isinstance(i, (bool, np.bool_)) for i in [metal, *donors]), "boolean index"
        )
        metal, donors = index(metal), [index(d) for d in donors]
    except Exception as exc:
        raise ValueError(f"invalid input: {exc}") from exc
    _require(isinstance(geometry, str) and geometry in COORDINATION, "unknown geometry")
    _require(start.shape == end.shape == (len(z), 3), "coordinates must have shape (N, 3)")
    _require(np.isfinite(start).all() and np.isfinite(end).all(), "non-finite coordinates")
    _require(all(0 <= i < len(z) for i in [metal, *donors]), "index out of range")
    _require(len({metal, *donors}) == len(donors) + 1, "metal and donor indices must be distinct")
    _require(len(donors) == COORDINATION[geometry], "donor count does not match geometry")
    _require(all(1 <= n <= 86 for n in z) and (radii > 0).all(), "element outside GFN2 range")
    _require(
        [i for i, n in enumerate(z) if n not in NONMETALS] == [metal], "need exactly one metal"
    )
    before = _describe("initial", start, radii, metal, donors, geometry)
    after = _describe("final", end, radii, metal, donors, geometry)
    _require(np.array_equal(before[0], after[0]), "ligand connectivity changed")
    _require(before[1] == after[1], "cis/trans donor assignment changed")
    _require(before[2] == after[2], "donor handedness changed")
    return True
