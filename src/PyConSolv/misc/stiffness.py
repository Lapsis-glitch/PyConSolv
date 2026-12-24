"""Which terms at a metal does nothing hold? An estimate before any simulation."""
from itertools import combinations
import math
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags, identity
from scipy.sparse.linalg import splu

KT = 0.593  # kcal/mol at 298 K
# Typical constants k of GAFF for bonds, angles and torsions within a ligand, for energies k (x - x0)^2 in
# kcal/mol, angstrom and radians. The last one is for flat torsions, for example in an aromatic ring.
STRETCH, BEND, TWIST, FLAT = 300.0, 60.0, 0.7, 5.0
LOOSE = {2: 0.2, 3: math.radians(12)}  # a length in angstrom or an angle that varies more is not held
SHAKEN = 0.1  # angstrom, typical displacement of an atom at room temperature


def _slopes(x, atoms):
    """Derivatives of a length, an angle or a torsion for each of its atoms, one array per direction.

    A straight angle can bend in two directions. Torsions about a nearly straight bond have none.
    """
    if len(atoms) == 2:
        u = (x[atoms[0]] - x[atoms[1]]) / np.linalg.norm(x[atoms[0]] - x[atoms[1]])
        return [np.array([u, -u])]
    if len(atoms) == 3:
        a, b = x[atoms[0]] - x[atoms[1]], x[atoms[2]] - x[atoms[1]]
        r, s = np.linalg.norm(a), np.linalg.norm(b)
        a, b, normal = a / r, b / s, np.cross(a / r, b / s)
        if np.linalg.norm(normal) > 0.02:
            normal /= np.linalg.norm(normal)
            ways = [(np.cross(a, normal), np.cross(normal, b))]
        else:
            across = np.cross(a, np.eye(3)[np.abs(a).argmin()])
            across /= np.linalg.norm(across)
            ways = [(across, across), (np.cross(a, across),) * 2]
        return [np.array([p / r, -p / r - q / s, q / s]) for p, q in ways]
    first, axis, last = np.diff(x[list(atoms)], axis=0)
    m, n, length = np.cross(first, axis), np.cross(axis, last), np.linalg.norm(axis)
    if min(np.linalg.norm(m) / np.linalg.norm(first), np.linalg.norm(n) / np.linalg.norm(last)) < 0.1 * length:
        return []
    p, q = (first @ axis) / length**2, (last @ axis) / length**2
    a, d = -length * m / (m @ m), length * n / (n @ n)
    return [np.array([a, -(1 + p) * a + q * d, p * a - (1 + q) * d, d])]


def _spread(x, held, free):
    """Thermal variation of each free term if only the held ones, given with their constants, act."""
    rows, columns, values, stiffness = [], [], [], []
    for atoms, value in held:
        for slope in _slopes(x, atoms):
            rows += [len(stiffness)] * slope.size
            columns += [3 * i + axis for i in atoms for axis in range(3)]
            values += slope.ravel().tolist()
            stiffness.append(2 * value)
    slopes = csr_matrix((values, (rows, columns)), shape=(len(stiffness), x.size))
    # The last term keeps motions finite that no other one holds.
    solver = splu((slopes.T @ diags(stiffness) @ slopes + 1e-3 * identity(x.size)).tocsc())
    spread = []
    for atoms in free:
        found = [0.0]
        for slope in _slopes(x, atoms):
            b = np.zeros(x.shape)
            b[list(atoms)] = slope
            found.append(math.sqrt(KT * (b.ravel() @ solver.solve(b.ravel()))))
        spread.append(max(found))
    return spread


def _flat(x, i, j, k, m):
    """Is this torsion within 15 degrees of 0 or 180 degrees?"""
    axis = x[k] - x[j]
    a, b = np.cross(x[i] - x[j], axis), np.cross(x[m] - x[k], axis)
    size = np.linalg.norm(a) * np.linalg.norm(b)
    return size > 0 and abs(a @ b) > math.cos(math.radians(15)) * size


def loose_terms(elements, x, inner, bonds, metals, constant):
    """Bonds and angles at metals that have no constant and are free to change.

    inner are the bonds within ligands, bonds those of the metals, constant(atoms) the force constant of
    a bond or an angle with a metal. This is a harmonic model of all bonds, angles and torsions, with
    typical constants for the ligands. Metals have no torsion terms.
    """
    near, own = ([set() for _ in x] for _ in range(2))
    for bonded, pairs in ((near, inner), (near, bonds), (own, inner)):
        for i, j in pairs:
            bonded[i].add(j)
            bonded[j].add(i)
    terms = [((i, j), STRETCH) for i, j in inner] + [((i, j), constant((i, j))) for i, j in bonds]
    for j, around in enumerate(near):
        for i, k in combinations(sorted(around), 2):
            terms.append(((i, j, k), constant((i, j, k)) if metals & {i, j, k} else BEND))
    for j, k in inner:
        # GAFF types come from the ligand alone. It has no barriers next to an sp carbon, as in an alkyne.
        if any(elements[i] == 'C' and len(own[i]) == 2 for i in (j, k)):
            continue
        planar = max(len(own[j]), len(own[k])) <= 3
        for i in own[j] - {k}:
            for m in own[k] - {i, j}:
                terms.append(((i, j, k, m), FLAT if planar and _flat(x, i, j, k, m) else TWIST))

    held = [(atoms, value) for atoms, value in terms if value > 0]
    free = [atoms for atoms, value in terms if not value > 0]  # also true for nan
    # In a planar group, an angle does not change at first when atoms leave the plane. Structures as they
    # occur in a simulation show whether they can.
    rng, spread = np.random.default_rng(0), np.zeros(len(free))
    for size in (0.0, SHAKEN, SHAKEN) if free else ():
        spread = np.maximum(spread, _spread(x + size * rng.standard_normal(x.shape), held, free))
    return [atoms for atoms, value in zip(free, spread) if value > LOOSE[len(atoms)]]


def missing_constants(directory):
    """Metal terms without a force constant that nothing else holds either.

    MCPB.py writes zero where the Hessian gives a negative constant. This is common and mostly does no
    harm, for example in ligands bound through neighbouring atoms, because other terms hold the same atoms.
    The bonds are those that LEaP will make, or before its input exists, those of MCPB.py.
    """
    from ..interfaces.amber import leap_bonds, read_solute
    from .frcmod_merge import metal_terms, read_fingerprint
    from .inputparser import neighbours

    directory = Path(directory)
    names, residues, elements, x = read_solute(directory)
    kind, metals, links = read_fingerprint(directory)
    table = {min(types, types[::-1]): (types, float(values.split()[0])) for _, types, values in metal_terms(
        (directory / 'LIG_mcpbpy.frcmod').read_text().splitlines(), metals)}
    bonds = links
    if (directory / 'LIG_tleap.in').is_file():
        bonds = list(leap_bonds(directory, names, residues).values())
    near = neighbours(elements, x)
    inner = [(i, j) for i, around in enumerate(near) for j in around if i < j and residues[i] == residues[j]]

    def key(atoms):
        types = tuple(kind[i] for i in atoms)
        return min(types, types[::-1])

    free = loose_terms(elements, x, inner, bonds, {i for i in kind if kind[i] in metals},
                       lambda atoms: table.get(key(atoms), (None, 0.0))[1])
    found = {key(atoms) for atoms in free}
    return ['-'.join(types) for name, (types, _) in table.items() if name in found]
