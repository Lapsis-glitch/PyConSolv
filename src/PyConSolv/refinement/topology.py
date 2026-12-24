"""AMBER topology of a metal complex, such as LIG_dry.prmtop from the parametrization pipeline.

GAFF2 has no metals, so a simulation of a complex needs a finished topology of the complex alone. Its
atoms can have another order than those of the search. The order is found from the bonds, and from
the angles at the metal, which tell cis from trans.
"""

from pathlib import Path

import numpy as np
from rdkit import Chem

from PyConSolv.ensemble.complexes import ComplexIdentity

CHARGE = 18.2223  # unit of the charges in the file
MOST = 100000  # assignments of equivalent atoms to compare
WRONG = 35.0  # degrees by which an angle at a metal or its donors may differ in topology and complex


class Rearranged(ValueError):
    """The ligands of the complex have another arrangement at the metal than those of the topology."""


def _sections(path, wanted):
    """These numerical sections of a topology."""
    out = {}
    for part in Path(path).read_text(errors="replace").split("%FLAG ")[1:]:
        name, *lines = part.splitlines()
        if name.strip() in wanted.split():
            text = " ".join(line for line in lines if not line.startswith("%"))
            out[name.strip()] = np.array(text.split(), dtype=float)
    missing = set(wanted.split()) - set(out)
    if missing:
        raise ValueError(f"{path} is not a complete AMBER topology: {', '.join(sorted(missing))} missing")
    return out


def read(path):
    """Atomic numbers, total charge, and the bonds and angles with their force constants and equilibrium values."""
    wanted = "ATOMIC_NUMBER CHARGE BOND_FORCE_CONSTANT BOND_EQUIL_VALUE ANGLE_FORCE_CONSTANT"
    wanted += " ANGLE_EQUIL_VALUE BONDS_INC_HYDROGEN BONDS_WITHOUT_HYDROGEN ANGLES_INC_HYDROGEN"
    out = _sections(path, wanted + " ANGLES_WITHOUT_HYDROGEN")
    terms = {}
    for kind, size in (("BOND", 2), ("ANGLE", 3)):
        rows = np.concatenate([out[f"{kind}S_{k}_HYDROGEN"] for k in ("INC", "WITHOUT")])
        rows = rows.astype(int).reshape(-1, size + 1)
        parameters = [out[f"{kind}_{k}"][rows[:, -1] - 1] for k in ("FORCE_CONSTANT", "EQUIL_VALUE")]
        terms[kind] = rows[:, :-1] // 3, *parameters
    return out["ATOMIC_NUMBER"].astype(int).tolist(), out["CHARGE"].sum() / CHARGE, terms


def balanced(system, path, order):
    """Text of a topology in which equivalent atoms have the same charge, and the largest change in e.

    RESP fits the charges to one conformer, where equivalent atoms differ. In a simulation, they would
    make a difference between orientations that are the same. Each donor has its own place at the
    metal and keeps its charge.
    """
    mol = ComplexIdentity._delocalized(system.mol)
    for k, i in enumerate((i for metal, donors in system.metals.items() for i in (metal, *donors)), 1):
        mol.GetAtomWithIdx(i).SetIsotope(k)
    rank = np.array(Chem.CanonicalRankAtoms(mol, breakTies=False))[order]
    before, rest = Path(path).read_text(errors="replace").split("%FLAG CHARGE", 1)
    _, flag, after = rest.partition("%FLAG ")
    old = np.array(" ".join(rest[: len(rest) - len(flag + after)].splitlines()[2:]).split(), dtype=float)
    new = (np.bincount(rank, old) / np.maximum(1, np.bincount(rank)))[rank]
    values = [f"{q:16.8E}" for q in new]
    lines = ["".join(values[i : i + 5]) for i in range(0, len(values), 5)]
    text = "\n".join([f"{before}%FLAG CHARGE", "%FORMAT(5E16.8)", *lines, flag + after])
    return text, float(np.abs(new - old).max() / CHARGE)


def _pruned(numbers, near, metals):
    """Remove all branches without a ring or a donor.

    Returns the remaining atoms, a label for each atom that describes its branches, and the atoms
    where these branches start. Equal branches of one atom can be exchanged freely.
    """
    left, label, branches = set(range(len(numbers))), {}, [[] for _ in numbers]

    def describe(i):
        return f"{numbers[i]}({','.join(sorted(label[b] for b in branches[i]))})"

    while True:
        ends = [i for i in left - metals if len(near[i] & left) == 1 and not near[i] & metals]
        if not ends:
            break
        for i in ends:
            label[i] = describe(i)
        for i in ends:
            branches[min(near[i] & left)].append(i)
        left -= set(ends)
    label.update({i: describe(i) for i in left})
    return sorted(left), label, branches


def _tell_sides_apart(atoms, near, label):
    """Mark the atoms on one side of every ring that looks the same after half a turn, such as phenyl.

    Three triphenylphosphines can be numbered in 663,552 equivalent ways, but only in 1,296 if no ring
    has its two sides exchanged. Both numberings of such a ring fit a topology equally well.
    """
    rest, marks = {i: near[i] & {*atoms} for i in atoms}, {}
    for start in (i for i in atoms if len(rest[i]) > 2):
        for first in rest[start]:
            path = [start, first]
            while len(rest[path[-1]]) == 2:
                path += rest[path[-1]] - {path[-2]}
            ring = path[1:-1]
            # Back at its start, the path has gone around a ring that no other bond leaves.
            if path[-1] == start and [label[i] for i in ring] == [label[i] for i in ring[::-1]]:
                marks.setdefault(frozenset(ring), ring[: len(ring) // 2])
    for i in (i for half in marks.values() for i in half):
        label[i] += "'"


def _graph(atoms, near, label, kinds):
    mol, place = Chem.RWMol(), {a: k for k, a in enumerate(atoms)}
    for a in atoms:
        node = Chem.Atom(6)
        node.SetIsotope(kinds.setdefault(label[a], len(kinds) + 1))  # used as the kind of an atom
        mol.AddAtom(node)
    for a in atoms:
        for b in near[a] & set(atoms):
            if a < b:
                mol.AddBond(place[a], place[b], Chem.BondType.SINGLE)
    mol = mol.GetMol()
    Chem.FastFindRings(mol)
    return mol


def _angles(x, i, j, k):
    u, v = x[i] - x[j], x[k] - x[j]
    cosine = (u * v).sum(-1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(v, axis=-1)
    return np.arccos(np.clip(cosine, -1, 1))


def _at_metals(numbers, angles, metals):
    """Which angles have a metal in the middle, or at one end with heavy atoms only."""
    ends = np.isin(angles[:, [0, 2]], list(metals)).any(axis=1)
    return np.isin(angles[:, 1], list(metals)) | ends & (np.asarray(numbers)[angles] > 1).all(axis=1)


def atom_order(system, path):
    """The atom of the complex behind each atom of the topology."""
    numbers, charge, terms = read(path)
    mol, x = system.mol, system.reference
    own = [a.GetAtomicNum() for a in mol.GetAtoms()]
    if sorted(numbers) != sorted(own):
        raise ValueError(
            f"{path} has {len(numbers)} atoms and the complex {len(own)}, or their elements differ. "
            "Use the topology of the complex without solvent"
        )
    total = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    if abs(charge - total) > 0.1:
        raise ValueError(f"The charge is {charge:.2f} in {path}, but {total} in the search")
    sides = []
    for z, bonds in (
        (numbers, terms["BOND"][0].tolist()),
        (own, [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]),
    ):
        near = [set() for _ in z]
        for i, j in bonds:
            near[i].add(j)
            near[j].add(i)
        kinds = {own[m] for m in system.metals}
        sides.append((near, *_pruned(z, near, {i for i, n in enumerate(z) if n in kinds})))
    (near, atoms, label, branches), (own_near, own_atoms, own_label, own_branches) = sides
    kinds, matches = {}, ()
    if sorted(label.values()) == sorted(own_label.values()):
        _tell_sides_apart(atoms, near, label)
        _tell_sides_apart(own_atoms, own_near, own_label)
        query, graph = _graph(atoms, near, label, kinds), _graph(own_atoms, own_near, own_label, kinds)
        if query.GetNumBonds() == graph.GetNumBonds():  # or else one could be a part of the other
            matches = graph.GetSubstructMatches(query, uniquify=False, maxMatches=MOST)
    if not matches:
        raise ValueError(f"The bonds in {path} are not those of the complex. Compare those to the metal")
    if len(matches) == MOST:
        raise ValueError(f"The atoms of {path} can be assigned to those of the complex in too many ways")

    maps = np.zeros((len(matches), len(numbers)), dtype=int)  # without the branches
    maps[:, atoms] = np.array(own_atoms)[np.array(matches)]
    cost, worst = np.zeros(len(maps)), np.zeros(len(maps))
    bonds, force, length = terms["BOND"]
    centres = {i for i, n in enumerate(numbers) if n in {own[m] for m in system.metals}}
    chosen = np.array([bool(set(b) & centres) for b in bonds.tolist()])
    i, j = maps[:, bonds[chosen]].transpose(2, 0, 1)
    cost += (force[chosen] * (np.linalg.norm(x[i] - x[j], axis=-1) - length[chosen]) ** 2).sum(1)
    angles, force, turn = terms["ANGLE"]
    bound = sorted(centres | set(bonds[chosen].ravel().tolist()))
    chosen = np.isin(angles[:, 1], list(centres))
    if chosen.any():
        off = _angles(x, *maps[:, angles[chosen]].transpose(2, 0, 1)) - turn[chosen]
        cost += (force[chosen] * off**2).sum(1)
        worst = np.degrees(np.abs(off)).max(1)
    if worst[cost.argmin()] > WRONG:
        raise Rearranged(f"The ligands in {path} have another arrangement than those of the complex")

    def completed(k):
        order = np.full(len(numbers), -1)
        todo = list(zip(atoms, maps[k, atoms]))
        while todo:
            a, b = todo.pop()
            order[a] = b
            inside = (sorted(branches[a], key=label.get), sorted(own_branches[b], key=own_label.get))
            todo += zip(*inside, strict=True)
        return order

    # Equivalent donors can differ in the angles between the metal and their branches.
    ranked = np.flatnonzero(worst <= WRONG)[np.argsort(cost[worst <= WRONG], kind="stable")]
    _, first = np.unique(maps[ranked][:, bound], axis=0, return_index=True)
    chosen = _at_metals(numbers, angles, centres) & ~chosen
    orders = {k: completed(k) for k in ranked[np.sort(first)]}
    for k, order in orders.items():
        cost[k] += (force[chosen] * (_angles(x, *order[angles[chosen]].T) - turn[chosen]) ** 2).sum()
    return orders[min(orders, key=lambda k: cost[k])]


def misfit(system, path, order, x):
    """Largest difference in degrees between angles at the metals or donors and those of a topology.

    order gives the atom of the complex behind each atom of the topology. x can have any number of
    leading dimensions.
    """
    numbers, _, terms = read(path)
    angles, _, turn = terms["ANGLE"]
    chosen = _at_metals(numbers, angles, np.flatnonzero(np.isin(order, list(system.metals))))
    off = _angles(np.moveaxis(np.asarray(x), -2, 0), *order[angles[chosen]].T).T - turn[chosen]
    return np.degrees(np.abs(off)).max(axis=-1, initial=0.0).T


def metal_bonds(system, path, order):
    """Atoms of the bonds to a metal, numbered as in the topology, and their lengths there in angstrom."""
    pairs, _, lengths = read(path)[2]["BOND"]
    chosen = np.isin(order[pairs], list(system.metals)).any(axis=1)
    return pairs[chosen], lengths[chosen]


def loose(system, path, order):
    """Bonds to a metal about which a ligand can turn, although the topology has no torsion term there.

    MCPB.py sets these terms to zero, so that only non-bonded forces decide how the ligand turns.
    """
    out = _sections(path, "DIHEDRAL_FORCE_CONSTANT DIHEDRALS_INC_HYDROGEN DIHEDRALS_WITHOUT_HYDROGEN")
    rows = np.concatenate([out[f"DIHEDRALS_{k}_HYDROGEN"] for k in ("INC", "WITHOUT")])
    rows = rows.astype(int).reshape(-1, 5)
    real = (rows[:, 3] >= 0) & (out["DIHEDRAL_FORCE_CONSTANT"][rows[:, 4] - 1] != 0)  # without impropers
    stiff = {frozenset(pair) for pair in order[np.abs(rows[real, 1:3]) // 3].tolist()}
    found = set()
    for _, i, j, _ in system.q:
        pair = sorted((int(i), int(j)), key=lambda a: a not in system.metals)
        if pair[0] in system.metals and frozenset(pair) not in stiff and system.mol.GetBondBetweenAtoms(*pair):
            found.add(tuple(pair))
    return [f"{system.elements[i]}{i + 1}-{system.elements[j]}{j + 1}" for i, j in sorted(found)]


def compared(system, path, order, x, equilibrium=()):
    """Every bond to a metal with its length in the topology and its mean length in the structures x.

    equilibrium has the equilibrium lengths that the simulation used, if they were others.
    """
    pairs, lengths = metal_bonds(system, path, order)
    used = equilibrium if len(equilibrium) else lengths
    rows = []
    for pair, length, own in zip(order[pairs].tolist(), lengths.tolist(), used):
        i, j = sorted(pair, key=lambda a: a not in system.metals)
        mean = np.linalg.norm(x[..., i, :] - x[..., j, :], axis=-1).mean()
        row = dict(topology=length, simulation=float(mean), equilibrium=float(own))
        name = f"{system.elements[i]}{i + 1}-{system.elements[j]}{j + 1}"
        rows.append(dict(bond=name, **{k: round(v, 3) for k, v in row.items()}))
    return rows


def renumberings(system, identity, atoms, geometries):
    """Equivalent numberings of these atoms, and a sign for each that is negative for reflections.

    Those that would turn all geometries into another isomer are left out.
    """
    return [
        (order, sign)
        for order, sign in identity.orders(atoms)
        if any(not system.validated(np.asarray(x)[order] * [1.0, 1.0, sign]) for x in geometries)
    ]


def fitting(system, identity, path, geometries):
    """These geometries with their atoms numbered as the topology needs them, or None.

    The angle terms of a topology keep the donors of a metal in one arrangement, and the ligands bent
    at their donors. Conformers with other angles do not fit. In those that fit, equivalent donors can
    have changed places. The first one decides which atom of the topology each of them is, and is
    returned as it is.
    """
    fits, order = [], None
    allowed = renumberings(system, identity, identity._bound, geometries)
    for x in map(np.asarray, geometries):
        if order is None:
            try:
                order = atom_order(system.adapted(x), path)
                if misfit(system, path, order, x) > WRONG:
                    order = None
            except Rearranged:
                pass
            fits.append(None if order is None else x)
            continue
        alike = [x[o] * [1.0, 1.0, sign] for o, sign in allowed]
        worst = misfit(system, path, order, alike)
        best = int(worst.argmin())
        fits.append(alike[best] if worst[best] <= WRONG else None)
    return fits
