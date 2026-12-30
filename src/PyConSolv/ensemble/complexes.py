"""Metal complexes for the conformer search.

The ligands are as flexible as organic molecules, and they can turn about their bonds to the metal.
Every proposal has the coordination sphere of a known structure, at first that of the input. Around
metals with four or six donors it stays the same, so that a search covers one stereoisomer. Other
coordination numbers and labile metals such as zinc are fluxional. There, an optimization may end with
the donors in other places. A free donor atom of a ligand may bind to any metal as well. Bonds to the
metal never break, and ligands with a multiple bond to it, such as a syn or anti alkylidene, do not
turn.

Bonds, bond orders and formal charges come from the coordinates. Bonds to the metal are ordinary
bonds here, so a neutral donor has a positive formal charge and the metal the opposite one. UFF takes
the place of MMFF94, which has no metals. Its own terms at the metal are poor. Restraints therefore
hold the coordination sphere in place until GFN2 takes over. A search first optimizes the input with
GFN2 and takes over all bond lengths and angles (`adapted`). Those of UFF are so far off that the
energy of a proposal would say little about the minimum it leads to.
"""

from copy import copy
from functools import partial
from itertools import combinations, permutations, zip_longest
from pathlib import Path
import warnings

import numpy as np
from rdkit import Chem, DistanceGeometry
from rdkit.Chem import AllChem, rdDistGeom, rdMolTransforms
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse.csgraph import connected_components

from PyConSolv.sampling.molecule import STRETCH, Result, wrap
from .backends import HARTREE
from .identity import Identity, TooManyMaps
from .optimizer import Internal
from .search import AMIDE, EVERY_60, Organic, turned
from .surface import BOHR

SINGLE, DOUBLE, TRIPLE = (getattr(Chem.BondType, k) for k in ("SINGLE", "DOUBLE", "TRIPLE"))
FLAT, LINEAR = Chem.HybridizationType.SP2, Chem.HybridizationType.SP
TABLE = Chem.GetPeriodicTable()

# Covalent radii of single, double and triple bonds (Pyykko, Atsumi) in angstrom, neutral valence,
# change of the valence with a positive charge, number of possible expansions by two, and the costs of
# a negative charge, a positive one and an expansion in a Lewis structure.
RULES = {
    "H": ((0.32, 0.32, 0.32), 1, 1, 0, 2.0, 2.0),
    "B": ((0.85, 0.78, 0.73), 3, -1, 0, 0.1, 2.0),
    "C": ((0.75, 0.67, 0.60), 4, -1, 0, 2.0, 2.0),
    "N": ((0.71, 0.60, 0.54), 3, 1, 0, 1.0, 0.6),
    "O": ((0.63, 0.57, 0.53), 2, 1, 0, 0.6, 1.0),
    "F": ((0.64, 0.59, 0.53), 1, 1, 0, 0.6, 2.0),
    "Si": ((1.16, 1.07, 1.02), 4, -1, 0, 2.0, 2.0),
    "P": ((1.11, 1.02, 0.94), 3, 1, 1, 1.0, 0.8),
    "S": ((1.03, 0.94, 0.95), 2, 1, 2, 0.6, 0.8),
    "Cl": ((0.99, 0.95, 0.93), 1, 1, 3, 0.6, 1.0),
    "As": ((1.21, 1.14, 1.06), 3, 1, 1, 1.0, 0.8),
    "Se": ((1.16, 1.07, 1.07), 2, 1, 2, 0.6, 0.8),
    "Br": ((1.14, 1.09, 1.10), 1, 1, 3, 0.6, 1.0),
    "I": ((1.33, 1.29, 1.25), 1, 1, 3, 0.6, 1.0),
}
# Bonds to a metal: length beyond the sum of covalent radii, the same relative to a bound neighbour of
# the atom, and the limit for ligands without any other bond to a metal, in angstrom
BOUND = 0.45, 0.35, 0.9
WEAK = 0.25  # the first limit for carbon, and for halogen atoms on carbon, whose contacts come and go
HALOGENS = "F", "Cl", "Br", "I"
FIRM = 1.15  # certain bonds between nonmetals are shorter than this multiple of the sum of the radii
# A flat atom with three neighbours binds a metal only if it is this far above their plane, in degrees.
# Nitrates fold further than carboxylates.
ASIDE = {"C": 30.0, "N": 45.0}
FIVE = "Si", "P", "As"  # these can bind a metal as their fifth neighbour, such as in phosphoranides
EXPANSION, MISFIT = 0.2, 0.3  # costs of an expanded octet and of a bond that is 0.1 angstrom off
ACROSS = np.array([-0.5, 0.5]) * np.pi
FLAT_ANGLES = np.array([0.0, 1.0]) * np.pi
STRAIGHT = 165.0  # degrees, atoms with two neighbours at a larger angle are linear
CUMULATED = 150.0  # the same between two double bonds of a ligand, as in an allene
RIGID = 4, 6  # numbers of donors that keep their places, except around these metals:
LABILE = set(
    "Li Na K Rb Cs Be Mg Ca Sr Ba Sc Y La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
    "Cu Ag Zn Cd Hg Ga In Tl Sn Pb Bi".split()
)
LONE = "N", "P", "As", "O", "S", "Se", *HALOGENS  # atoms that can bind to a metal in addition
# Which of them are proposed to do so. The nitrogen atoms of amides and pyrroles are not.
ARM = "[N,P,As,O,S,Se;!+;!X4;!$(N*=[O,S,Se])]", "[n;X2]"
REACH = 0.6  # angstrom beyond the sum of covalent radii up to which such a contact is kept
TURNED = 0.9  # mean cosine between the bonds of two equal arrangements around a metal, at least
# Regular arrangements of the donors: square and tetrahedron, octahedron and trigonal prism.
REGULAR = {
    4: [
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]],
        [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]],
    ],
    6: [
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        [[x, y, z] for x, y in ((2, 0), (-1, 3**0.5), (-1, -(3**0.5))) for z in (3**0.5, -(3**0.5))],
    ],
}
# Four donors are a square if one square fits them better than all others by this mean cosine. That is so
# if opposite donors are more than 120 degrees apart.
SQUARE = 0.08
TWIST = 60.0  # degrees by which fixed torsions at these metals may change
APART = 65.0  # degrees, least angle between ligands in new places around the other metals
SMALL = 7  # atoms, larger chelate rings do not hold the angle at the metal
TRIPLES = 20  # largest number of bond triples that tell a sphere from its mirror image
SLACK, BENT = 0.02, 10.0  # room of the restraints: contacts of the metal, and angles at the donors
SPREAD = 0.03  # angstrom, the same for the distances between the donors
STIFF = 2000.0, 3000.0  # force that holds bonds to metals and others
SAME_ANGLE = 1.5, 5.0  # room and force for the angles of a minimum
ODD = 12.0  # degrees by which an angle of a proposal may differ from the usual one, which counts otherwise
TOUCH = 0.62, 0.82  # contacts that need the soft repulsion and those it aims at, in van der Waals radii
# Hydrogen atoms on carbon up to the first distance from a metal, at most the second number of them, are
# pulled to the third beyond the sum of covalent radii, to find minima with agostic bonds. In angstrom.
PULL = 4.0, 6, 0.2
SHIFT = 1.2  # angstrom, no atom of two equal conformers is further apart
MARGIN = 0.3  # angstrom by which bonds to a metal may be longer and other contacts shorter than in the input
# An atom next to a donor is bound to its metal, too, if it is closer than this multiple of the sum of the
# radii and the angle at the donor is smaller than this. The limits come from the structures of 526 searches.
SIDE_ON = 1.1, 80.0
LONGER = 0.25  # angstrom by which a bond to a metal has to be longer than in the input to be reported
# UFF has no hydrogen bonds and pushes them open. The clean-up therefore closes a contact between a
# hydrogen atom on N or O and one of these atoms to the length given here, in angstrom. The contact may be
# longer by the first number below, and the angle at the hydrogen atom has to be above the second. The
# third is the force.
BRIDGES = {"F": 1.8, "O": 1.8, "N": 1.9, "Cl": 2.3, "S": 2.4, "Br": 2.5, "Se": 2.5, "I": 2.7}
CATCH, HOOK, HOLD = 0.8, 100.0, 2e4


# Reading -------------------------------------------------------------------------------------


def read_xyz(path, every=False):
    """Elements and coordinates of the first structure, or elements and lists of coordinates and
    comments of all structures."""
    lines, structures, comments = Path(path).read_text().splitlines(), [], []
    while any(line.strip() for line in lines) and (every or not structures):
        try:
            size = int(lines[0])
            rows = [line.split() for line in lines[2 : 2 + size]]
            elements = [row[0].capitalize() for row in rows]
            x = np.array([row[1:4] for row in rows], dtype=float)
            numbers = [TABLE.GetAtomicNumber(e) for e in elements]
        except (IndexError, ValueError, RuntimeError) as error:
            raise ValueError(f"{path} is not an XYZ file with element symbols") from error
        if len(rows) != size or x.shape != (size, 3) or not min(numbers, default=0):
            raise ValueError(f"{path} is incomplete")
        if structures and elements != first:
            raise ValueError(f"The structures in {path} have different atoms")
        first = elements
        structures.append(x)
        comments.append(lines[1].strip())
        lines = lines[2 + size :]
    if not structures:
        raise ValueError(f"{path} is empty")
    return (first, structures, comments) if every else (first, structures[0])


def write_structures(path, elements, geometries, comments):
    text = ""
    for x, comment in zip(geometries, comments, strict=True):
        rows = zip(elements, np.asarray(x).tolist(), strict=True)
        text += f"{len(elements)}\n{comment}\n"
        text += "".join(f"{e:2s} {a:14.8f} {b:14.8f} {c:14.8f}\n" for e, (a, b, c) in rows)
    Path(path).write_text(text)


def connect(elements, x):
    """Bonded pairs from distances. A hydrogen atom on a nonmetal has no other bond."""
    radius = np.array([TABLE.GetRcovalent(e) for e in elements])
    metal = np.array([e not in RULES for e in elements])
    hydrogen = np.array([e == "H" for e in elements])
    distance = np.linalg.norm(x[:, None] - x[None], axis=2)
    total = radius[:, None] + radius
    excess = distance - total
    close = np.where(metal[:, None] | metal, excess < BOUND[0], distance < 1.25 * total)
    # Atoms on opposite sides of a small ring come almost as close as bonded ones, for example the
    # phosphorus atoms of a diphosphinoamine. Clusters of boron do have bonds of this length.
    plain = np.array([e in RULES and e not in ("H", "B") for e in elements])
    plain = plain[:, None] & plain
    firm = plain & (distance < FIRM * total) & (distance > 0)
    close &= firm | ~(plain & (firm.astype(float) @ firm > 0))
    partners = np.flatnonzero(~hydrogen & ~metal)
    for h in np.flatnonzero(hydrogen):
        if len(partners):
            nearest = partners[distance[h, partners].argmin()]
            if distance[h, nearest] < 1.25 * total[h, nearest]:
                close[h] = close[:, h] = False
                close[h, nearest] = close[nearest, h] = True
    np.fill_diagonal(close, False)
    # The neighbours of a donor are often near the metal as well without being bound to it.
    for m in np.flatnonzero(metal):
        full = []  # atoms without room for a bond to this metal, such as those of a carboxylate
        for i in np.flatnonzero(close[m] & ~metal):
            own = np.flatnonzero(close[i] & ~metal)
            height = ASIDE.get(elements[i], 0.0)
            if len(own) == 3 and _beside(x[own] - x[i], x[m] - x[i], height):
                full.append(i)
            elif (firm[i, own] | hydrogen[own]).sum() > 3:
                closer = (close[m, own] & (excess[m, own] < excess[m, i])).any()
                if closer or elements[i] not in FIVE:
                    full.append(i)
        close[m, full] = close[full, m] = False
        lost = [m]
        while len(lost):  # without its neighbour, an atom can count as unbound as well
            lost = []
            for i in np.flatnonzero(close[m] & ~metal):
                others = np.flatnonzero(close[i] & close[m] & ~metal)
                if len(others):
                    unbound = excess[m, i] > excess[m, others].min() + BOUND[1]
                else:
                    organic = "C" in {elements[n] for n in np.flatnonzero(close[i])}
                    kind = elements[i] == "C" or (elements[i] in HALOGENS and organic)
                    unbound = kind and excess[m, i] > WEAK
                if unbound:
                    lost.append(i)
            close[m, lost] = close[lost, m] = False
    # Weakly bound ligands: the closest atom of every fragment that has no metal yet
    count, part = connected_components(close)
    for k in range(count):
        own = np.flatnonzero((part == k) & ~hydrogen)
        if len(own) and metal.any() and not metal[own].any():
            near = excess[np.ix_(metal, own)]
            m, i = np.unravel_index(near.argmin(), near.shape)
            if near[m, i] < BOUND[2]:
                m, i = np.flatnonzero(metal)[m], own[i]
                close[m, i] = close[i, m] = True
    return [(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(close, 1)))]


def _beside(near, metal, height):
    """Is a metal beside a flat atom with three neighbours, such as the carbon atom of a carboxylate?

    All vectors start at this atom. It has room for a bond only above and below the plane, if the
    metal is higher than this many degrees.
    """
    near = near / np.linalg.norm(near, axis=1)[:, None]
    if np.linalg.norm(near.sum(axis=0)) > 0.45:  # 0 in a plane, 1 for the angles of a tetrahedron
        return False
    normal = np.cross(near[1] - near[0], near[2] - near[0])
    sine = abs(normal @ metal) / np.linalg.norm(normal) / np.linalg.norm(metal)
    return sine < np.sin(np.radians(height))


def _can_double(elements, near, metal, i):
    """Can the bond between a metal and atom i have a higher order?

    Lone pairs shorten the bonds to amides, alkoxides and halides, but these ligands still turn. The
    same holds for carbenes next to a heteroatom, such as N-heterocyclic ones.
    """
    others = [elements[n] for n in near[i] if elements[n] in RULES]
    if elements[i] in ("C", "Si"):
        return len(others) < 2 or (len(others) == 2 and set(others) <= {"C", "H", "Si"})
    return len(others) <= {"N": 1, "P": 1, "As": 1, "B": 1, "O": 0, "S": 0, "Se": 0}.get(elements[i], -1)


def lewis(elements, x, pairs):
    """Bond orders and formal charges of the best Lewis structure. Metals can have any valence.

    It has the fewest charges and expanded octets, and bond lengths that suit the orders.
    """
    atoms, bonds = len(elements), len(pairs)
    size = 2 * bonds + 3 * atoms  # double and triple bonds, negative and positive charge, expansion
    cost, most, rows, sums = np.zeros(size), np.zeros(size), [], []

    near = [[] for _ in elements]
    for i, j in pairs:
        near[i].append(j)
        near[j].append(i)

    def radius(e, order):
        if e in RULES:
            return RULES[e][0][order]
        return (0.90, 0.79, 0.73)[order] * TABLE.GetRcovalent(e)

    for b, (i, j) in enumerate(pairs):
        length = np.linalg.norm(x[i] - x[j])
        off = [length - radius(elements[i], k) - radius(elements[j], k) for k in range(3)]
        misfit = np.minimum(MISFIT * (np.array(off) / 0.1) ** 2, 3.0)
        cost[2 * b : 2 * b + 2] = misfit[1:] - misfit[0]
        if elements[i] in RULES and elements[j] in RULES:
            most[2 * b : 2 * b + 2] = "H" not in (elements[i], elements[j])
        elif elements[i] in RULES or elements[j] in RULES:
            most[2 * b : 2 * b + 2] = _can_double(elements, near, *((j, i) if elements[i] in RULES else (i, j)))
        row = np.zeros(size)
        row[2 * b : 2 * b + 2] = 1
        rows.append(row)
        sums.append((0, 1))
    for i, e in enumerate(elements):
        if e not in RULES:
            continue
        _, valence, change, expansions, minus, plus = RULES[e]
        first = 2 * bonds + 3 * i
        donor = any(elements[n] not in RULES for n in near[i])
        cost[first : first + 3] = minus, 0.1 * plus if donor else plus, EXPANSION
        most[first : first + 3] = 2, 1, expansions
        row = np.zeros(size)
        row[first : first + 3] = -1 if e == "B" else 1, -change, -2
        own = [b for b, pair in enumerate(pairs) if i in pair]
        for b in own:
            row[2 * b : 2 * b + 2] = 1, 2
        rows.append(row)
        sums.append((valence - len(own),) * 2)
        if expansions:  # RDKit has no cations with the highest valence
            row = np.zeros(size)
            row[first + 1 : first + 3] = 1
            rows.append(row)
            sums.append((0, expansions))
    low, high = np.array(sums, dtype=float).T
    limits = LinearConstraint(np.array(rows), low, high)
    solve = partial(milp, cost, integrality=np.ones(size), bounds=Bounds(0, most), constraints=limits)
    with warnings.catch_warnings():
        # SciPy warns that it hands this option on to its solver. With more threads, the solver would
        # start them again for every complex, and hang in processes that are forked afterwards.
        warnings.simplefilter("ignore", RuntimeWarning)
        best = solve(options=dict(threads=1))
        if best.status == 4:  # not started, because it has run with more threads in this process
            best = solve()
    if best.x is None:
        raise ValueError("No Lewis structure fits these coordinates. Check hydrogens and bonds")
    found = np.round(best.x).astype(int)
    orders = 1 + found[: 2 * bonds : 2] + 2 * found[1 : 2 * bonds : 2]
    minus, plus = found[2 * bonds :: 3], found[2 * bonds + 1 :: 3]
    return orders.tolist(), (plus - minus).tolist()


def load_complex(path, charge=0):
    return perceive(*read_xyz(path), charge)


def lasting(elements, structures):
    """Bonds of the first structure, without those to a metal that are broken in another one.

    Between conformers a free donor atom can bind to the metal and leave it again. Other bonds to a
    metal may stretch as far as in a search, which is further than `connect` allows.
    """
    pairs, others = connect(elements, structures[0]), np.asarray(structures)

    def holds(i, j):
        most = STRETCH * (TABLE.GetRcovalent(elements[i]) + TABLE.GetRcovalent(elements[j]))
        return np.linalg.norm(others[:, i] - others[:, j], axis=1).max() <= most

    return [(i, j) for i, j in pairs if {elements[i], elements[j]} <= set(RULES) or holds(i, j)]


def perceive(elements, x, charge=0, pairs=None):
    """Molecule of a closed-shell complex with these coordinates and, if given, these bonds."""
    metals = [i for i, e in enumerate(elements) if e not in RULES]
    if not metals:
        raise ValueError("Found no metal. Use --smiles or --sdf for organic molecules")
    electrons = sum(TABLE.GetAtomicNumber(e) for e in elements) - charge
    if electrons % 2:
        raise ValueError(f"{electrons} electrons cannot all be paired. Check --charge")
    pairs = connect(elements, x) if pairs is None else pairs
    orders, charges = lewis(elements, x, pairs)
    charges[metals[0]] = charge - sum(charges)
    mol = Chem.RWMol()
    for e, q in zip(elements, charges, strict=True):
        atom = Chem.Atom(e)
        atom.SetNoImplicit(True)
        atom.SetFormalCharge(int(q))
        mol.AddAtom(atom)
    for (i, j), order in zip(pairs, orders, strict=True):
        mol.AddBond(i, j, (SINGLE, DOUBLE, TRIPLE)[order - 1])
    mol = mol.GetMol()
    if len(Chem.GetMolFrags(mol)) > 1:
        raise ValueError(
            "Expected one connected complex. Remove counterions and solvent molecules, or check the "
            "distances between the metal and its donors"
        )
    try:
        Chem.SanitizeMol(mol)
    except Chem.MolSanitizeException as error:
        raise ValueError(f"No Lewis structure fits these coordinates: {error}") from error
    conformer = Chem.Conformer(len(elements))
    conformer.SetPositions(x)
    mol.AddConformer(conformer, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol)
    for atom in mol.GetAtoms():  # RDKit also labels square and octahedral centres
        if atom.GetChiralTag() not in (Chem.CHI_TETRAHEDRAL_CW, Chem.CHI_TETRAHEDRAL_CCW):
            atom.SetChiralTag(Chem.CHI_UNSPECIFIED)
    alike, unlabelled = _equal_bonds(mol), set()
    for bond in mol.GetBonds():
        ends = bond.GetBeginAtom(), bond.GetEndAtom()
        if any(a.GetIdx() in metals or _turning_donor(a) or _straight(a, x) for a in ends):
            unlabelled.add(alike[bond.GetIdx()])
        elif bond.GetStereo() != Chem.BondStereo.STEREONONE:
            # The label of a twisted bond changes easily. Those of donors are also held as torsions.
            first, last = bond.GetStereoAtoms()
            quartet = first, *(a.GetIdx() for a in ends), last
            held = not bond.IsInRing() and any(n.GetIdx() in metals for a in ends for n in a.GetNeighbors())
            most = np.radians(TWIST / 2 if held else TWIST)
            if abs(np.cos(rdMolTransforms.GetDihedralRad(conformer, *quartet))) < np.cos(most):
                unlabelled.add(alike[bond.GetIdx()])
    for bond in mol.GetBonds():
        if alike[bond.GetIdx()] in unlabelled:
            bond.SetStereo(Chem.BondStereo.STEREONONE)
    return mol


def _equal_bonds(mol):
    """A name for each bond that it shares with all equivalent bonds, whether they are cis or trans."""
    plain = Chem.Mol(mol)
    for bond in plain.GetBonds():
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    rank = list(Chem.CanonicalRankAtoms(plain, breakTies=False))
    return [frozenset((rank[b.GetBeginAtomIdx()], rank[b.GetEndAtomIdx()])) for b in mol.GetBonds()]


def _turning_donor(atom):
    """Is this a donor of one metal whose double bond has no fixed E or Z form?

    At the O or S of a carbonyl or thiocarbonyl group, the metal can move from one lone pair to the
    other. The C of an isocyanide is nearly straight, and a bend can turn to any side.
    """
    metals = [n for n in atom.GetNeighbors() if n.GetSymbol() not in RULES]
    return atom.GetSymbol() in ("C", "O", "S", "Se") and atom.GetDegree() == 2 and len(metals) == 1


def _straight(atom, x):
    """Has this atom two neighbours in line, or almost?"""
    near = atom.GetNeighbors()
    if len(near) != 2:
        return False
    double = all(bond.GetBondType() == DOUBLE for bond in atom.GetBonds())
    limit = CUMULATED if double and all(n.GetSymbol() in RULES for n in near) else STRAIGHT
    return _angle(x, near[0].GetIdx(), atom.GetIdx(), near[1].GetIdx()) > limit


def _swinging_donor(atom):
    """Is this the N of an imido or nitrosyl ligand with a multiple bond to one metal?

    It has no syn and anti form like an alkylidene. If it is bent, the bend can turn to any side,
    which only needs a straight geometry on the way.
    """
    metals = [n for n in atom.GetNeighbors() if n.GetSymbol() not in RULES]
    if atom.GetSymbol() != "N" or atom.GetDegree() != 2 or len(metals) != 1:
        return False
    return atom.GetOwningMol().GetBondBetweenAtoms(atom.GetIdx(), metals[0].GetIdx()).GetBondType() != SINGLE


def described(mol):
    """What the program has read, for the user to check. Atom numbers count from one."""
    text = []
    for a in mol.GetAtoms():
        if a.GetSymbol() in RULES:
            continue
        donors = []
        for bond in a.GetBonds():
            d = bond.GetOtherAtom(a)
            kind = {DOUBLE: " (double bond)", TRIPLE: " (triple bond)"}.get(bond.GetBondType(), "")
            donors.append(f"{d.GetSymbol()}{d.GetIdx() + 1}{kind}")
        text.append(f"{a.GetSymbol()}{a.GetIdx() + 1} is bound to {', '.join(donors)}")
        if a.GetSymbol() == "Ni" and len(donors) == 6:
            text.append(
                "Warning: nickel(II) with six donors usually has two unpaired electrons. The search assumes "
                "that all electrons are paired, so its structures and energies can be wrong"
            )
    return ". ".join(text)


def has_metal(mol):
    return any(a.GetSymbol() not in RULES for a in mol.GetAtoms())


# Geometry ------------------------------------------------------------------------------------


def _angle(x, i, j, k):
    """Angle at j in degrees."""
    u, v = x[i] - x[j], x[k] - x[j]
    return float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))


def _opposite(a, b, angle):
    """Third side of a triangle with the sides a and b and the angle between them in degrees."""
    return float(np.sqrt(a**2 + b**2 - 2 * a * b * np.cos(np.radians(angle))))


def _positions(field):
    x = np.reshape(field.Positions(), (-1, 3))
    return x if np.isfinite(x).all() else None


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _alike(a, b):
    """Mean cosine between corresponding directions a and b (..., n, 3) after the best rotation."""
    product = np.swapaxes(a, -1, -2) @ b
    size, sign = np.linalg.svd(product, compute_uv=False), np.sign(np.linalg.det(product))
    return (size[..., 0] + size[..., 1] + sign * size[..., 2]) / a.shape[-2]


def _superposed(a, b, reflect=False):
    """RMSD of two sets of points after the best rotation, or after a reflection as well."""
    a, b = (a - a.mean(0)) * (-1 if reflect else 1), b - b.mean(0)
    u, _, v = np.linalg.svd(a.T @ b)
    u[:, -1] *= np.sign(np.linalg.det(u @ v))
    return float(np.sqrt(((a @ u @ v - b) ** 2).sum(1).mean()))


def _across(a, b, c, first, second, torsion):
    """Distance between the ends of three bonds a, b, c for angles and torsion in degrees."""
    first, second, torsion = np.radians([first, second, torsion])
    along = b - a * np.cos(first) - c * np.cos(second)
    side, other = a * np.sin(first), c * np.sin(second)
    apart = side**2 + other**2 - 2 * side * other * np.cos(torsion)
    return float(np.sqrt(along**2 + max(apart, 0.0)))


# The molecule --------------------------------------------------------------------------------


class Complex(Organic):
    """A complex with the bonds of its input structure.

    The donors keep their places around metals in `fixed`. Around the others they can rearrange.
    """

    most_orders = 256  # several triphenylphosphines have many thousands
    patience = 200  # the surface around labile metals is flat
    adapts = True
    vague = True  # the restraints leave some room
    watched = True  # they take twice as many evaluations as those of organic molecules
    persistence = 4  # small complexes have few conformers, some of which are hard to reach
    steps = 1000
    gentle = True  # UFF destroys conformers with short contacts to the metal, such as agostic ones

    def __init__(self, mol, new_bonds=True):
        self.reference = self.given = x = mol.GetConformer().GetPositions()
        self.new_bonds = new_bonds  # may free donor atoms and C-H bonds bind to a metal?
        self.accepted = [self.reference]  # structures whose additional bonds to a metal are wanted
        # The edges of the restraints slow the minimizer down. With 250 atoms it needs up to 6000 steps.
        self.settling = max(Organic.settling, 25 * mol.GetNumAtoms())
        self._places_of = {}  # see _arrangements
        mol = Chem.Mol(mol)
        near = [[n.GetIdx() for n in a.GetNeighbors()] for a in mol.GetAtoms()]
        self.metals = {a.GetIdx(): near[a.GetIdx()] for a in mol.GetAtoms() if a.GetSymbol() not in RULES}
        for metal, donors in self.metals.items():
            if any(mol.GetBondBetweenAtoms(i, j) for i, j in combinations(donors, 2)):
                raise ValueError(
                    "Ligands bound through neighbouring atoms, such as alkenes, cyclopentadienyl and "
                    "arenes, and metal-metal bonds are not supported"
                )
            mol.GetAtomWithIdx(metal).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        # RDKit does not know the angles at donors, such as the linear nitrogen of an imido ligand.
        for a in mol.GetAtoms():
            i, sp = a.GetIdx(), a.GetHybridization() == LINEAR
            if len(near[i]) == 2:
                if _straight(a, x):
                    a.SetHybridization(LINEAR)
                elif sp or i in self.metals:
                    a.SetHybridization(FLAT)
            elif i in self.metals:
                a.SetHybridization(Chem.HybridizationType.SP3D2)
        self.rank = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
        # The same with equal oxygen atoms in groups such as nitrate, whose Lewis structure tells them apart.
        self.kind = list(Chem.CanonicalRankAtoms(Identity._delocalized(mol), breakTies=False))
        self.caps = self._find_caps(mol, near)
        symbols = [a.GetSymbol() for a in mol.GetAtoms()]
        self.fixed = {m for m, donors in self.metals.items() if len(donors) in RIGID} - {
            m for m in self.metals if symbols[m] in LABILE
        }
        self._open(mol)
        self.loose = np.array(
            [(m, i) for m in self.metals for i, e in enumerate(symbols) if e in LONE and i not in near[m]], int
        ).reshape(-1, 2)
        self.radii = radii = np.array([TABLE.GetRcovalent(e) for e in symbols])
        self.within = radii[self.loose].sum(1) + REACH
        path, arms = Chem.GetDistanceMatrix(mol), map(Chem.MolFromSmarts, ARM)
        free = {i for arm in arms for i, in mol.GetSubstructMatches(arm)}
        self.arms = [
            (int(i), int(m), float(radii[i] + radii[m] - 0.1), float(radii[i] + radii[m] + 0.4))
            for m, i in self.loose
            if new_bonds and i in free and path[m, i] >= 4 and len(self.metals[m]) < 6
        ]
        # UFF has no parameters for some metals. The restraints make the differences unimportant.
        self.typed = Chem.RWMol(mol)
        for metal in self.metals:
            atom = self.typed.GetAtomWithIdx(metal)
            atom.SetAtomicNum(42)
            atom.SetFormalCharge(0)
            atom.SetHybridization(Chem.HybridizationType.SP3D2)
        # The angle at a halogen atom is 180 degrees in UFF, and RDKit divides by its sine. With several
        # neighbours, for example two metals, a halogen therefore becomes the element before it. This
        # has the same electrons, almost the same size and a suitable angle.
        for atom in self.typed.GetAtoms():
            if atom.GetSymbol() in HALOGENS and atom.GetDegree() > 1:
                atom.SetAtomicNum(atom.GetAtomicNum() - 1)
                atom.SetFormalCharge(atom.GetFormalCharge() - 1)
            # UFF knows selenium and arsenic only with four pairs of electrons, not in C=Se, for example.
            if AllChem.GetUFFVdWParams(self.typed, atom.GetIdx(), atom.GetIdx()) is None:
                atom.SetHybridization(Chem.HybridizationType.SP3)
        self.typed = self.typed.GetMol()
        if not AllChem.UFFHasAllMoleculeParams(self.typed):
            raise ValueError("UFF has no parameters for a ligand of this complex")
        # Force constants and lengths of the bonds in UFF, which the restraints pull against
        ends = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
        stretch = AllChem.GetUFFBondStretchParams
        self.springs = {frozenset(pair): stretch(self.typed, *pair) or (0.0, 0.0) for pair in ends}
        self._hold(mol)
        super().__init__(mol)
        vdw = np.array([1.7 if i in self.metals else TABLE.GetRvdw(e) for i, e in enumerate(self.elements)])
        path = Chem.GetDistanceMatrix(mol)[self.i, self.j]
        self.contact = np.where(path > 2, vdw[self.i] + vdw[self.j], 0.0)
        self.touching = np.where(path > 3, vdw[self.i] + vdw[self.j], 0.0)  # the rest is held by torsions
        lengths, depths = zip(*[AllChem.GetUFFVdWParams(self.typed, i, i) for i in range(len(vdw))])
        self.repulsion = [np.sqrt(np.outer(a, a))[self.i, self.j] for a in (lengths, depths)]
        metal = np.isin(self.i, list(self.metals)) | np.isin(self.j, list(self.metals))
        light = ~self.heavy[self.i] | ~self.heavy[self.j]
        self.touching[metal & light & (self.touching > 0)] = 2.4  # room for agostic contacts
        self._add_bridges()
        given = np.linalg.norm(self.reference[self.i] - self.reference[self.j], axis=1)
        self.touched = self._alike_pairs(given < 1.15 * self.length)  # contacts of the input are not new
        bound = self.bond & (np.isin(self.i, list(self.metals)) | np.isin(self.j, list(self.metals)))
        self.longest[bound] = np.maximum(self.longest, given + MARGIN)[bound]
        self._bound_pairs = self.i[bound], self.j[bound], 0.65 * self.length[bound]
        self.hands = {
            c: around for c, around in self.hands.items() if c not in self.metals and c not in self.caps
        }
        self.invertible = [c for c in self.invertible if not set(c) & set(self.metals)] + self.bent
        self.wagging = [c for c in self.wagging if not set(c) & set(self.metals)]
        self.cranks = [part for part in self.cranks if not {end[0] for end in part[3]} & set(self.metals)]
        self._add_folds()
        pairs, self.beside = {(m, n) for m, donors in self.metals.items() for d in donors for n in near[d]}, {}
        for m, n in sorted(pairs):  # heavy atoms next to a donor and their metal, by kind
            if self.heavy[n] and n not in self.metals and n not in self.metals[m]:
                self.beside.setdefault((self.kind[m], self.kind[n]), []).append((m, n))
        # Fixed axes may turn by TWIST to either side, which makes a difference if half a turn does not.
        # Conformers are compared without the hydrogen atoms on carbon.
        light = np.flatnonzero(~self.heavy).tolist()
        plain = {h for h in light if self.elements[self._near(h)[0]] == "C"}
        path = Chem.GetDistanceMatrix(mol)
        self.reachable = [(m, h) for m in self.metals for h in sorted(plain) if path[m, h] > 2]
        self.agostic_length = {m: radii[m] + TABLE.GetRcovalent("H") + PULL[2] for m in self.metals}
        self.marks += [
            q for q, fold in zip(self.torsions_held, self.fold) if fold == 2 and not plain & {*q}
        ]
        self._bounds, self.shape = {}, ([], [])

    def _add_bridges(self):
        """Hydrogen bonds that can form: hydrogen, its neighbour, acceptor and the length in the clean-up."""
        arms = map(Chem.MolFromSmarts, ARM)
        free = {i for arm in arms for i, in self.mol.GetSubstructMatches(arm)}
        free -= {i for i in free if set(self._near(i)) & set(self.metals)}
        free |= {i for i, e in enumerate(self.elements) if e in ("O", *HALOGENS)}
        path, out = Chem.GetDistanceMatrix(self.mol), []
        for h in np.flatnonzero(~self.heavy).tolist():
            near = self._near(h)
            if len(near) == 1 and self.elements[near[0]] in ("N", "O"):
                out += [(h, near[0], a) for a in sorted(free) if self.elements[a] in BRIDGES and path[h, a] > 3]
        self.bridges = np.array(out, int).reshape(-1, 3)
        self.bridge_length = np.array([BRIDGES[self.elements[a]] for *_, a in out])
        # The soft repulsion only has to keep these atoms from falling into each other.
        length = {frozenset((h, a)): BRIDGES[self.elements[a]] for h, _, a in out}
        for p, pair in enumerate(zip(self.i.tolist(), self.j.tolist())):
            if frozenset(pair) in length:
                self.touching[p] = 0.8 * length[frozenset(pair)] / TOUCH[1]

    def bridged(self, x):
        """Rows of `bridges` that are hydrogen bonds in x, one for each hydrogen atom, and their lengths."""
        h, d, a = self.bridges.T
        u, v = x[d] - x[h], x[a] - x[h]
        length = np.linalg.norm(v, axis=1)
        cosine = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * length)
        beyond, best = length - self.bridge_length, {}
        for k in np.flatnonzero((beyond < CATCH) & (cosine < np.cos(np.radians(HOOK)))).tolist():
            if h[k] not in best or beyond[k] < beyond[best[h[k]]]:
                best[h[k]] = k
        return [(k, float(length[k])) for k in best.values()]

    def _add_folds(self):
        """Flat chelate rings can fold along the line between the donors, to either side."""
        self.folds, rings = [], self.mol.GetRingInfo()
        for atoms, bonds in zip(rings.AtomRings(), rings.BondRings()):
            places = [k for k, a in enumerate(atoms) if a in self.metals]
            if len(places) == 1 and len(atoms) <= SMALL and not self._pucker(atoms, bonds):
                metal, first, *between, last = np.roll(atoms, -places[0]).tolist()
                self.marks.append((metal, first, last, between[-1]))
                self.folds += self._part([first, *between, last, metal], len(between))

    def _open(self, mol):
        """Bonds to metals that can rearrange, and the pairs and triples of them to compare."""
        rings = [set(ring) for ring in mol.GetRingInfo().AtomRings() if len(ring) <= SMALL]
        spokes, pairs, triples, self.movable, self.ligands = [], [], [], set(), []
        for metal, donors in self.metals.items():
            if metal in self.fixed:
                continue
            places = range(len(spokes), len(spokes) + len(donors))
            spokes += [(metal, d) for d in donors]
            pairs += combinations(places, 2)
            triples += list(combinations(places, 3))[:TRIPLES]
            tied = np.array([[any({d, e} <= ring for ring in rings) for e in donors] for d in donors])
            self.movable |= {frozenset(p) for p in combinations(donors, 2)} - {
                frozenset((donors[i], donors[j])) for i, j in zip(*np.nonzero(tied))
            }
            count, group = connected_components(tied)
            self.sphere_freedom += count - 1
            for k in range(count):
                own = [d for d, g in zip(donors, group) if g == k]
                atoms, fresh = set(own), list(own)
                while fresh:
                    new = {n.GetIdx() for n in mol.GetAtomWithIdx(fresh.pop()).GetNeighbors()} - atoms - {metal}
                    atoms |= new
                    fresh += new
                # Ligands with another donor, or bound to another metal, cannot move as a whole.
                if not (atoms - set(own)) & set(donors) and not atoms & set(self.metals):
                    self.ligands.append((metal, own, sorted(atoms)))
        self.spokes, self.pairs, self.triples = (
            np.array(part, int).reshape(-1, n) for part, n in ((spokes, 2), (pairs, 2), (triples, 3))
        )

    def adapted(self, x):
        """A copy whose proposals have the bond lengths, angles and coordination sphere of x.

        The checks still compare with the input. x may be a proposal itself. Its bond lengths are those
        of the structure it comes from, but some of its angles may have changed.
        """
        new, x = copy(self), np.asarray(x, dtype=float)
        new.reference, new._bounds = x, {}
        new.lengths = {(m, d): float(np.linalg.norm(x[m] - x[d])) for m, d in self.lengths}
        new.angles_held = [(i, j, k, _angle(x, i, j, k)) for i, j, k, _ in self.angles_held]
        bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in self.mol.GetBonds()]
        angles = [
            (i, j, k)
            for j in range(len(x))
            if j not in self.metals
            for i, k in combinations([n for n in self._near(j) if n not in self.metals], 2)
        ]
        room, force = SAME_ANGLE
        wide = [_angle(x, *atoms) for atoms in angles]
        if self.shape[1]:
            usual = [0.5 * (low + high) for *_, low, high, _ in self.shape[1]]
            wide = [a if abs(a - b) < ODD else b for a, b in zip(wide, usual)]
        bend = [(*atoms, False, a - room, min(a + room, 180.0), force) for atoms, a in zip(angles, wide)]
        lengths = [(i, j, np.linalg.norm(x[i] - x[j])) for i, j in bonds if not {i, j} & set(self.metals)]
        aims = [self._against(*bond, STIFF[1]) for bond in lengths]
        stretch = [(i, j, False, aim, aim, STIFF[1]) for (i, j, _), aim in zip(lengths, aims)]
        new.shape = stretch, bend
        return new

    def _against(self, i, j, length, force):
        """What a restraint has to aim at to give a bond this length against the pull of UFF."""
        stiffness, usual = self.springs[frozenset((i, j))]
        return float(length + stiffness * (length - usual) / force)

    def _supported(self, mol):
        pass  # tested above, with UFF

    def _add_nitrogen(self):
        """Also the freedom of oxygen and sulfur donors with hydrogens, and of ether donors.

        Water turns about its bond to the metal like an NH2 group. The hydrogen of an alcohol, or of a
        hydroxide between two metals, and the lone pair of an ether can be on either side.
        """
        super()._add_nitrogen()
        self.bent = []
        for a in self.mol.GetAtoms():
            i, near = a.GetIdx(), self._near(a.GetIdx())
            if a.GetAtomicNum() not in (8, 16) or len(near) != 3 or not set(near) & set(self.metals):
                continue
            hydrogens = [n for n in near if not self.heavy[n]]
            others = [n for n in near if self.heavy[n]]
            if len(hydrogens) == 2:
                beside = self._beside(others[0], i)
                if beside is not None:
                    self.q.append((beside, others[0], i, hydrogens[0]))
                    self.hands[i] = [others[0], *hydrogens]
            elif len(hydrogens) == 1:
                self.bent.append((hydrogens[0], i, *others))
            elif not hydrogens and i not in self.stereo and len({self.rank[n] for n in near}) == 3:
                self.bent.append((i, *near))
        self.invertible += self.bent

    @staticmethod
    def _find_caps(mol, near):
        """Atoms with three equivalent ends, such as CF3, C(CH3)3 and NH3, and these ends.

        Turning such a group by 120 degrees changes nothing. Its orientation is not searched and does
        not distinguish conformers.
        """

        def kind(i):
            a = mol.GetAtomWithIdx(i)
            hydrogens = sum(mol.GetAtomWithIdx(n).GetAtomicNum() == 1 for n in near[i])
            z = a.GetAtomicNum()
            end = len(near[i]) == 1 or (z in (6, 14) and len(near[i]) == 4 and hydrogens == 3)
            return (z, len(near[i])) if end else None

        caps = {}
        for a in mol.GetAtoms():
            i = a.GetIdx()
            if a.GetSymbol() not in RULES or len(near[i]) != 4:
                continue
            kinds = [kind(n) for n in near[i]]
            for k in set(kinds) - {None}:
                ends = [n for n, other in zip(near[i], kinds) if other == k]
                plain = a.GetAtomicNum() == 6 and k[0] == 1  # hydrogens on carbon never count
                if len(ends) == 3 and not plain:
                    caps[i] = ends
        return caps

    def _hold(self, mol):
        """What the restraints and checks refer to."""
        x = self.reference
        self.mol, self.heavy = mol, np.array([a.GetAtomicNum() > 1 for a in mol.GetAtoms()])
        self.lengths, self.angles_held, self.torsions_held = {}, [], []
        same = lambda atoms: len({self.rank[a] for a in atoms}) < len(atoms)
        found = []  # torsions, whether half a turn exchanges equivalent atoms, and ideal angles or None
        alike = _equal_bonds(mol)
        free = self._free_doubles(alike)
        for metal, donors in self.metals.items():
            multiple = [d for d in donors if mol.GetBondBetweenAtoms(metal, d).GetBondType() != SINGLE]
            for d in donors:
                self.lengths[metal, d] = float(np.linalg.norm(x[metal] - x[d]))
                others = [n for n in self._near(d) if n != metal]
                self.angles_held += [(metal, d, k, _angle(x, metal, d, k)) for k in others]
                atom = mol.GetAtomWithIdx(d)
                turning = atom.GetHybridization() == LINEAR or _swinging_donor(atom)
                turning |= atom.GetSymbol() == "C" and _turning_donor(atom)
                if d in multiple and others and not turning:
                    # Syn and anti refer to another ligand with a multiple bond, if there is one.
                    square = [m for m in multiple if m != d and 60 < _angle(x, m, metal, d) < 130]
                    first = square[0] if square else self._beside(metal, d)
                    others.sort(key=lambda k: not self.heavy[k])
                    if first is not None:
                        found.append(((first, metal, d, others[0]), same(others), None))
                # Double bonds of a donor, for example in imines
                for bond in atom.GetBonds():
                    k = bond.GetOtherAtomIdx(d)
                    ends = [n for n in self._near(k) if n != d]
                    turning = bond.GetBondType() != DOUBLE or alike[bond.GetIdx()] in free
                    if k != metal and ends and not (turning or bond.IsInRing()):
                        found.append(((metal, d, k, ends[0]), same(ends), FLAT_ANGLES))
        # Axes of crowded biaryls are stereo elements that RDKit does not see. A chelate ring of five atoms
        # keeps them almost flat, and in one of six atoms only four substituents stop them, as in QUINAP.
        for i, j in mol.GetSubstructMatches(Chem.MolFromSmarts("[a]-[a]")):
            around = [[n for n in self._near(a) if n != b] for a, b in ((i, j), (j, i))]
            crowded = sum(sum(self.heavy[self._near(n)]) > 2 for side in around for n in side)
            bond = mol.GetBondBetweenAtoms(i, j)
            turning = bond.GetIsAromatic() or bond.IsInRingSize(5) or bond.IsInRingSize(6) and crowded < 4
            if crowded > 2 and not turning and all(len(side) == 2 for side in around):
                found.append(((around[0][0], i, j, around[1][0]), any(map(same, around)), ACROSS))
        self._limit_torsions(found, alike)
        self.turning = self._turning_doubles(alike, free)

    def _limit_torsions(self, found, alike):
        """Which torsions are held, and how far they can turn.

        They are held at their angle in the input, or at the ideal one if they differ much. Then the twist
        can also have the other sign, and be larger than in the input. If they differ too much, the bond can
        turn. With equal atoms at one end, no angle makes another compound. Equal bonds are treated alike.
        """
        off, best = {}, []
        angles = self._dihedrals(self.reference, [quartet for quartet, *_ in found])
        kinds = [alike[self.mol.GetBondBetweenAtoms(*quartet[1:3]).GetIdx()] for quartet, *_ in found]
        for angle, kind, (*_, ideal) in zip(angles, kinds, found):
            best.append(angle if ideal is None else min(ideal, key=lambda a: abs(wrap(angle - a))))
            off[kind] = max(off.get(kind, 0.0), np.degrees(abs(wrap(angle - best[-1]))))
        held = [k for k, kind in enumerate(kinds) if off[kind] <= TWIST]
        off = np.array([off[kinds[k]] for k in held])
        self.torsions_held = [found[k][0] for k in held]
        self.fold = np.array([1 + found[k][1] for k in held])  # 2 if half a turn exchanges equivalent atoms
        self.torsions_wanted = np.where(off > TWIST / 2, np.array(best)[held], angles[held])
        # By how many degrees they can change before the force field holds them, and before the structure is
        # another compound.
        self.room = np.maximum(TWIST / 2, off)
        self.most = np.where(self.fold == 2, 90.0, np.where(off > TWIST / 2, off + TWIST / 2, TWIST))

    def orientations(self, room=0.0):
        """Torsions that a simulation has to hold, their angles and free widths in radians.

        AMBER topologies have no torsion terms at the metal. Other torsions only need a barrier, and
        none if half a turn leads to an equivalent structure. Those that the input twists by more than
        room degrees have more room.
        """
        return [
            (quartet, float(angle), 0.0 if metal else float(np.radians(max(room, own))))
            for quartet, angle, fold, own in zip(self.torsions_held, self.torsions_wanted, self.fold, self.room)
            for metal in [bool(set(quartet[1:3]) & set(self.metals))]
            if metal or fold == 1
        ]

    def _near(self, i):
        return [n.GetIdx() for n in self.mol.GetAtomWithIdx(i).GetNeighbors()]

    @staticmethod
    def _dihedrals(x, quartets):
        conformer = Chem.Conformer(len(x))
        conformer.SetPositions(np.asarray(x, dtype=float))
        angle = rdMolTransforms.GetDihedralRad
        return np.array([angle(conformer, *map(int, q)) for q in quartets])

    @property
    def compared(self):
        return super().compared | set(self.spokes.ravel().tolist())

    @property
    def even(self):
        odd = np.zeros(len(self.triples), dtype=bool)
        return np.concatenate([super().even, np.ones(len(self.pairs), dtype=bool), odd])

    def fingerprint(self, x):
        return np.concatenate([super().fingerprint(x), self._places(np.asarray(x))])

    def _places(self, x):
        """Arrangement of the donors around metals that can rearrange, for coordinates (..., atoms, 3).

        These are the angles between all bonds to a metal. The triple products of three bonds, between
        -1 and 1, tell an arrangement from its mirror image.
        """
        metal, donor = self.spokes.T
        u = x[..., donor, :] - x[..., metal, :]
        u = u / np.linalg.norm(u, axis=-1, keepdims=True)
        a, b = (u[..., k, :] for k in self.pairs.T)
        angles = np.arccos(np.clip((a * b).sum(-1), -1, 1))
        a, b, c = (u[..., k, :] for k in self.triples.T)
        return np.concatenate([angles, (np.cross(a, b) * c).sum(-1)], axis=-1)

    def rearranged(self, x, rng, tries=20):
        """Let two ligands change places around a metal, or turn one about it to a random place."""
        x = np.asarray(x, dtype=float)

        def turn(y, ligand, axis, angle):
            metal, _, atoms = ligand
            return turned(y, atoms, x[metal], axis, angle)

        for _ in range(tries):
            first = self.ligands[rng.integers(len(self.ligands))]
            metal, own, _ = first
            others = [ligand for ligand in self.ligands if ligand[0] == metal and ligand[1] != own]
            if others and rng.random() < 0.5:
                second = others[rng.integers(len(others))]
                u, v = (_unit(_unit(x[donors] - x[metal]).sum(0)) for _, donors, _ in (first, second))
                axis, angle = np.cross(u, v), np.arccos(np.clip(u @ v, -1, 1))
                if np.linalg.norm(axis) < 1e-3:
                    axis = np.cross(u, rng.normal(size=3))
                y = turn(turn(x, first, axis, angle), second, axis, -angle)
                for ligand, towards in ((first, v), (second, u)):
                    if len(ligand[1]) > 1:  # chelate rings can take any orientation there
                        y = turn(y, ligand, towards, rng.uniform(-np.pi, np.pi))
            else:
                y = turn(x, first, rng.normal(size=3), rng.normal(0, np.pi / 3))
            places = _unit(y[self.metals[metal]] - y[metal])
            near = np.degrees(np.arccos(np.clip(places @ places.T, -1, 1)))
            pairs = combinations(range(len(places)), 2)
            donors = self.metals[metal]
            if all(near[i, j] > APART for i, j in pairs if frozenset((donors[i], donors[j])) in self.movable):
                return y
        return x

    def renumbered(self, x, orders):  # at once, as symmetric ligands can give thousands of orders
        quartets, orders = np.array([*self.q, *self.marks], int).reshape(-1, 4), np.array(orders)
        a, b, c, d = np.moveaxis(x[orders[:, quartets]], 2, 0)
        axis = c - b
        p, q = np.cross(b - a, axis), np.cross(axis, d - c)
        along = (np.cross(p, q) * axis).sum(-1) / np.linalg.norm(axis, axis=-1)
        angles = np.arctan2(along, (p * q).sum(-1))
        return np.concatenate([angles, self._places(x[orders])], axis=1)

    # Freedom ------------------------------------------------------------------------------------

    def _beside(self, centre, other):
        """Atom that defines the torsion about the bond between centre and other, or None.

        At a metal this is the donor closest to a right angle, if the two bonds are not in line.
        Otherwise it is an atom without an equivalent one, if there is any, because then the torsion
        has fewer equivalent values.
        """
        near = [n.GetIdx() for n in self.mol.GetAtomWithIdx(centre).GetNeighbors()]
        near = [n for n in near if n != other and self.heavy[n]]
        if centre in self.caps or not near:
            return None
        if centre in self.metals:
            tilt = [abs(_angle(self.reference, n, centre, other) - 90) for n in near]
            best = int(np.argmin(tilt))
            return near[best] if tilt[best] < STRAIGHT - 90 else None
        ranks = [self.rank[n] for n in near]
        mol = self.mol
        return min(near, key=lambda n: (ranks.count(self.rank[n]), -mol.GetAtomWithIdx(n).GetAtomicNum(), n))

    def _rotors(self, mol):
        """Single bonds outside rings, also those to the metal, with two ends that can turn."""
        fixed, out = [m[:2] for m in mol.GetSubstructMatches(AMIDE)], []
        fixed = {frozenset(pair) for pair in fixed + [q[1:3] for q in self.torsions_held]}
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            ends = bond.GetBeginAtom(), bond.GetEndAtom()
            linear = LINEAR in (a.GetHybridization() for a in ends)
            turns = bond.GetBondType() == SINGLE or any(map(_turning_donor, ends))
            turns |= bool({i, j} & set(self.metals)) and any(map(_swinging_donor, ends))
            turns |= frozenset((i, j)) in self.turning
            if not turns or bond.IsInRing() or linear or {i, j} in fixed:
                continue
            first, last = self._beside(i, j), self._beside(j, i)
            if first is not None and last is not None:
                out.append((first, i, j, last))
        return out

    def _free_doubles(self, alike):
        """Kinds of double bonds without a cis and a trans form.

        They have a straight end or one that can bend to any side, or they end at phosphorus with three
        more neighbours, as in M-N=PR3 and M-PR2=NR.
        """
        free = set()
        for bond in self.mol.GetBonds():
            for a in (bond.GetBeginAtom(), bond.GetEndAtom()):
                bends = a.GetHybridization() == LINEAR or _turning_donor(a) or _swinging_donor(a)
                if bond.GetBondType() == DOUBLE and (bends or a.GetDegree() > 3):
                    free.add(alike[bond.GetIdx()])
        return free

    def _turning_doubles(self, alike, free):
        """Double bonds outside rings that can turn, because they are free or because the input is not flat."""
        held = {frozenset(q[1:3]) for q in self.torsions_held}
        doubles, turning = {}, set(free)
        for bond in self.mol.GetBonds():
            ends = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            around = [[n for n in self._near(a) if n != b] for a, b in (ends, ends[::-1])]
            rigid = LINEAR in (a.GetHybridization() for a in (bond.GetBeginAtom(), bond.GetEndAtom()))
            rigid |= bond.IsInRing() or bool(set(ends) & set(self.metals))
            if bond.GetBondType() != DOUBLE or rigid or not all(around):
                continue
            doubles[frozenset(ends)] = alike[bond.GetIdx()]
            if bond.GetStereo() == Chem.BondStereo.STEREONONE and frozenset(ends) not in held:
                quartets = [(a, *ends, b) for a in around[0] for b in around[1]]
                angles = self._dihedrals(self.reference, quartets)
                if (np.abs(np.cos(angles)) < np.cos(np.radians(TWIST))).any():
                    turning.add(alike[bond.GetIdx()])
        return {bond for bond, kind in doubles.items() if kind in turning}

    def _ideal(self, rotor):
        if set(rotor[1:3]) & set(self.metals):
            return EVERY_60
        for a, b in (rotor[1:3], rotor[2:0:-1]):
            ortho = [n for n in self._near(a) if n != b]
            if self.mol.GetAtomWithIdx(a).GetIsAromatic() and len(ortho) == 2:
                if all(sum(self.heavy[self._near(n)]) > 2 for n in ortho):
                    return ACROSS  # groups between two others on an aromatic ring
        return super()._ideal(rotor)

    def _pucker(self, atoms, bonds):
        """Chelate rings count like others, but the angles at the metal do not make them flexible."""
        if not set(atoms) & set(self.metals):
            return super()._pucker(atoms, bonds)
        inner = [b for b in bonds if not {*self._ends(b)} & set(self.metals)]
        turns = sum(map(self._turns, inner))
        return max(1, turns + len(bonds) - len(inner) - 3) if turns and len(atoms) > 4 else 0

    def _ends(self, bond):
        bond = self.mol.GetBondWithIdx(bond)
        return bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()

    # Force field ----------------------------------------------------------------------------------

    def field(self, mol, held=True, reach=10.0):
        """UFF for the coordinates of mol, with their coordination sphere and hydrogen bonds held."""
        typed, x = Chem.Mol(self.typed), mol.GetConformer().GetPositions()
        typed.GetConformer().SetPositions(x)
        field = AllChem.UFFGetMoleculeForceField(typed, vdwThresh=reach)
        field.Initialize()
        field.molecule = typed  # the force field does not keep it alive
        if held:
            pairs = [(i, j, self._against(i, j, r, STIFF[0]), 0.0) for (i, j), r in self.lengths.items()]
            for metal, donors in self.metals.items():
                y = self.reference if metal in self.fixed else x
                for i, j in combinations(donors, 2):
                    sides = self.lengths[metal, i], self.lengths[metal, j]
                    pairs.append((i, j, _opposite(*sides, _angle(y, i, metal, j)), SPREAD))
            pairs += [(int(m), int(i), length, SLACK) for (m, i), length in self._bound_too(x)]
            for i, j, length, room in pairs:
                field.UFFAddDistanceConstraint(i, j, False, length - room, length + room, STIFF[0])
            for k, length in self.bridged(x):
                h, _, a = self.bridges[k].tolist()
                field.UFFAddDistanceConstraint(h, a, False, 0.0, min(length, self.bridge_length[k]), HOLD)
            for i, j, k, angle in self.angles_held:
                low, high = max(angle - BENT, 0.0), min(angle + BENT, 180.0)
                field.UFFAddAngleConstraint(i, j, k, False, low, high, 1.0)
            for stretch in self.shape[0]:
                field.UFFAddDistanceConstraint(*stretch)
            for bend in self.shape[1]:
                field.UFFAddAngleConstraint(*bend)
            now = self._dihedrals(x, self.torsions_held)
            for quartet, angle, room in zip(self.torsions_held, np.degrees(now - self._turned(now)), self.room):
                low, high = float(angle - room), float(angle + room)
                field.UFFAddTorsionConstraint(*quartet, False, low, high, 10.0)
        return field

    def _bound_too(self, x, clear=0.0):
        """Contacts between metals and free donor atoms, with their lengths."""
        length = np.linalg.norm(x[self.loose[:, 0]] - x[self.loose[:, 1]], axis=1)
        close = length < self.within - clear
        return list(zip(self.loose[close], length[close].tolist()))

    def _bound_bonds(self, x, clear=0.0):
        """The same for the hydrogen atoms of C-H bonds."""
        if not self.reachable:
            return []
        m, h = np.transpose(self.reachable)
        length = np.linalg.norm(x[m] - x[h], axis=1)
        beyond = length - [self.agostic_length[metal] for metal in m]
        return [(self.reachable[k], float(length[k])) for k in np.flatnonzero(beyond < PULL[2] - clear)]

    def also_bound(self, x, clear=0.0):
        """Free donor atoms and C-H bonds that have bound to a metal, for the user.

        Atom numbers count from one. Contacts of the input do not count, nor do neighbours of a donor,
        which are always close. clear is by how many angstrom these bonds have to be shorter than the
        longest ones that count.

        The input can have such a contact, and equivalent atoms can make it in other conformers. There
        are new ones only if a structure has more contacts of this kind than the input. Those just
        beyond the limit in the input only count if they have become shorter by MARGIN.
        """

        def bound(x, clear=0.0):
            """Metal, atom and length of the contacts of each kind, the shortest one for each carbon atom."""
            found, kinds = self._bound_too(x, clear) + self._bound_bonds(x, clear), {}
            for (m, i), length in sorted(found, key=lambda contact: contact[1]):
                m, i = int(m), int(i)
                if not set(self._near(i)) & set(self.metals[m]):
                    atom = i if self.heavy[i] else self._near(i)[0]
                    kind = kinds.setdefault((self.kind[m], self.kind[atom]), {})
                    kind.setdefault((m, atom), (m, i, length))
            return {kind: list(contacts.values()) for kind, contacts in kinds.items()}

        known = {}  # lengths below which the first, second and so on contact of each kind is new
        for given in self.accepted:
            bonds = {kind: len(contacts) for kind, contacts in bound(given).items()}
            for kind, contacts in bound(given, -MARGIN).items():
                limits = [length - MARGIN for *_, length in contacts]
                limits[: bonds.get(kind, 0)] = [0.0] * bonds.get(kind, 0)
                pairs = zip_longest(known.get(kind, []), limits, fillvalue=np.inf)
                known[kind] = [min(pair) for pair in pairs]
        new = []
        for kind, contacts in bound(np.asarray(x, dtype=float), clear).items():
            limits = known.get(kind, [])
            new += [c for k, c in enumerate(contacts) if k >= len(limits) or c[2] < limits[k]]
        new.sort()
        return [f"{self.elements[m]}{m + 1}-{self.elements[i]}{i + 1} {length:.2f}" for m, i, length in new]

    def stretched(self, x):
        """Bonds to a metal that are much longer than in the input, for the user.

        Equal bonds are compared in the order of their lengths, because the search numbers equivalent atoms anew.
        """
        kinds, out = {}, []
        for metal, donors in self.metals.items():
            for d in donors:
                kinds.setdefault((self.kind[metal], self.kind[d]), []).append((metal, d))
        for bonds in kinds.values():
            m, d = np.transpose(bonds)
            now, given = (np.linalg.norm(y[m] - y[d], axis=1) for y in (np.asarray(x, dtype=float), self.reference))
            for k, usual in zip(np.argsort(now), np.sort(given)):
                if now[k] > usual + LONGER:
                    out.append((*bonds[k], now[k], usual))
        return [
            f"{self.elements[m]}{m + 1}-{self.elements[d]}{d + 1} {length:.2f} instead of {usual:.2f}"
            for m, d, length, usual in sorted(out)
        ]

    def overbound(self, x, clear=0.0):
        """Has a free donor atom or a C-H bond bound to a metal although this is not wanted?"""
        return not self.new_bonds and bool(self.also_bound(x, clear))

    def crowded(self, x):
        """Are there atoms so close to each other that UFF would tear bonds?"""
        return bool((np.linalg.norm(x[self.i] - x[self.j], axis=1) < TOUCH[0] * self.touching).any())

    def parted(self, x, drift=5.0, force=200.0):
        """Separate groups that have been turned into each other, by a soft repulsion instead of UFF.

        Nothing else changes, and no torsion moves more than drift degrees.
        """
        if not self.crowded(x):
            return x
        distance = np.linalg.norm(x[self.i] - x[self.j], axis=1)
        field, goal = self.field(self.at(x), reach=0.0), TOUCH[1] * self.touching
        self._hold_torsions(field, x, drift, force)
        for p in np.flatnonzero(distance < goal + 2.0 * (goal > 0)):
            pair = int(self.i[p]), int(self.j[p])
            field.UFFAddDistanceConstraint(*pair, False, float(goal[p]), 1e4, 10.0)
        field.Minimize(maxIts=200, forceTol=0.05, energyTol=1e-3)
        return _positions(field)

    def _hold_torsions(self, field, x, drift, force):
        for quartet, angle in zip(self.q, np.degrees(self.angles(x))):
            field.UFFAddTorsionConstraint(*quartet, False, float(angle) - drift, float(angle) + drift, force)

    def tidy(self, x, drift=5.0, force=200.0, steps=60):
        """Remove clashes while no torsion moves more than drift degrees."""
        x = self.parted(x, drift, force)
        if x is None:
            return None
        field = self.field(self.at(x))
        self._hold_torsions(field, x, drift, force)
        field.Minimize(maxIts=steps, forceTol=0.05, energyTol=1e-3)
        return _positions(field)

    def strain(self, x):
        return self.field(self.at(x)).CalcEnergy()

    def relax(self, x, steps=1000):
        """Minimum of UFF. The restraints have edges, so its gradient does not vanish exactly."""
        r = Result(x, self.check(x))
        if r.reason:
            return r
        field = self.field(self.at(x))
        r.initial = field.CalcEnergy()
        if not np.isfinite(r.initial):
            r.reason = "initial_energy"
            return r
        r.converged = field.Minimize(maxIts=steps, forceTol=1e-3, energyTol=1e-6) == 0
        r.x, r.energy = np.reshape(field.Positions(), (-1, 3)), field.CalcEnergy()
        r.residual = float(np.max(np.abs(field.CalcGrad())))
        if not np.isfinite([r.energy, r.residual]).all() or not np.isfinite(r.x).all():
            r.reason = "nonfinite"
        else:
            r.reason = "" if r.converged else "iterations"
            r.reason = r.reason or self.check(r.x)
        return r

    def contacts(self, x):
        """Pairs of atoms at less than 90% of their van der Waals distance, and the stiffness in GFN2.

        This is an average over 90 contacts in proposals for four complexes.
        """
        length = np.linalg.norm(x[self.i] - x[self.j], axis=1)
        near = np.flatnonzero(length < 0.9 * self.contact)
        heavy = self.heavy[self.i[near]] & self.heavy[self.j[near]]
        beyond = 0.8 - length[near] / self.contact[near]
        return near, np.minimum(np.where(heavy, 36.0, 12.0) * np.exp(10 * beyond), 50.0)

    def contact_hessian(self, x):
        """Their share of the Cartesian Hessian at x, all in atomic units."""
        near, force = self.contacts(x * BOHR)
        i, j, n = self.i[near], self.j[near], len(x)
        u = _unit(x[i] - x[j])
        blocks = (force * BOHR**2 / HARTREE)[:, None, None] * u[:, :, None] * u[:, None, :]
        out = np.zeros((n, n, 3, 3))
        for a, b, sign in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
            np.add.at(out, (a, b), sign * blocks)
        return out.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)

    def curvature(self, x):
        return Softened(self, self.field(self.at(x), held=False), x)

    def internal(self, x):
        pairs = ((i, self._near(i)) for i in range(len(self.heavy)) if i not in self.metals)
        straight = [i for i, near in pairs if len(near) == 2 and _angle(x, near[0], i, near[1]) > STRAIGHT]
        return Internal(self.mol, self.metals, x, straight, [pair for pair, _ in self._bound_too(x * BOHR)])

    def agostic(self, x):
        """C-H bonds that a metal may bind: the two atoms to pull together and the length to aim at.

        These are the nearest ones that are not bound yet, and only one of each methyl group.
        """
        out, (most, number, beyond) = [], PULL
        for metal in self.metals:
            hydrogens = [h for m, h in self.reachable if m == metal]
            goal = float(self.agostic_length[metal])
            length = np.linalg.norm(x[hydrogens] - x[metal], axis=1)
            seen, bonds = set(), []
            for k in np.argsort(length, kind="stable"):
                (carbon,) = self._near(hydrogens[k])
                group = [h for h in self._near(carbon) if h in hydrogens]
                name = carbon if len(group) > 2 else hydrogens[k]
                if goal + beyond < length[k] < most and name not in seen:
                    bonds.append(((metal, hydrogens[k]), goal))
                seen.add(name)
            out += bonds[:number]
        return out

    # Checks ---------------------------------------------------------------------------------------

    def check(self, x):
        x = np.asarray(x, dtype=float)
        return super().check(x) or self._changed(x) or ("new_bond" if self.overbound(x) else "")

    def validated(self, x):
        x = np.asarray(x, dtype=float)
        return super().validated(x) or ("new_bond" if self.side_on(x) else "")

    def side_on(self, x):
        """Has an atom next to a donor bound to the metal as well?

        GFN2-xTB can pull the carbon atom between the donors of a xanthate to palladium, by 0.5 angstrom.
        The ligand is then bound through neighbouring atoms, which makes it another compound. Contacts of
        the input do not count, also if equivalent atoms make them. Neither do atoms with a neighbour that
        has bound to the metal in addition, such as the sulfur atom of a triflate that becomes chelating.
        """
        longest, widest = SIDE_ON

        def sharp(y, pairs, limit, widest):
            """Distances with a small angle at the donor. The others are ordinary ones and become infinite."""
            m, n = np.transpose(pairs)
            lengths = np.linalg.norm(y[m] - y[n], axis=1)
            for k in np.flatnonzero(lengths < limit):
                metal, atom = pairs[k]
                donors = [d for d in self._near(atom) if d in self.metals[metal]]
                if min(_angle(y, metal, d, atom) for d in donors) >= widest:
                    lengths[k] = np.inf
            return lengths

        for pairs in self.beside.values():
            metal, atom = pairs[0]
            limit = longest * (self.radii[metal] + self.radii[atom])
            now = sharp(x, pairs, limit, widest)
            if (now >= limit).all():
                continue
            new = {(int(i), int(j)) for (i, j), _ in self._bound_too(x) + self._bound_bonds(x)}
            for k, (metal, atom) in enumerate(pairs):
                if any((metal, j) in new for j in self._near(atom)):
                    now[k] = np.inf
            # An angle that is larger by 10 degrees makes a distance longer by about MARGIN.
            given = [sharp(y, pairs, limit + MARGIN, widest + 10) for y in self.accepted]
            if (np.sort(now) < np.minimum(limit, np.min(np.sort(given), axis=0) - MARGIN)).any():
                return True
        return False

    def collapsed(self, x):
        """Has a donor fallen into its metal? GFN2-xTB has such holes, and nothing returns from them."""
        i, j, shortest = self._bound_pairs
        return bool((np.linalg.norm(x[i] - x[j], axis=1) < shortest).any())

    def _alike_pairs(self, chosen):
        """These pairs of atoms and all equivalent ones, because conformers can have other atom numbers."""
        path = Chem.GetDistanceMatrix(self.mol)[self.i, self.j].astype(int)
        ranks = np.sort(np.array(self.kind)[np.stack([self.i, self.j], axis=1)], axis=1)
        kinds = [tuple(kind) for kind in np.column_stack([ranks, path]).tolist()]
        alike = {kinds[p] for p in np.flatnonzero(chosen & ~self.bond)}
        return chosen | np.array([kind in alike for kind in kinds])

    def _unbonded(self):
        """Atoms next to a donor may come close to its metal, as well as donor atoms and C-H and C-F bonds."""
        path = Chem.GetDistanceMatrix(self.mol)[self.i, self.j]
        metal = np.isin(self.i, list(self.metals)) | np.isin(self.j, list(self.metals))
        weak = [
            not self.heavy[i] or (e in HALOGENS and "C" in {self.elements[n] for n in self._near(i)})
            for i, e in enumerate(self.elements)
        ]
        weak = np.array(weak) | np.isin(self.elements, LONE)
        weak = weak[self.i] | weak[self.j]
        return super()._unbonded() & ~self.touched & ~(metal & ((path < 4) | weak))

    def _arrangements(self, metal):
        """Bonds to a metal after all exchanges of the donors that keep the arrangement of the input, and
        after all others.

        If the input is distorted, its places differ even after some exchanges that change nothing in
        the nearest regular arrangement, such as that of two opposite donors in a square. The result
        still counts as the arrangement of the input. A metal with eight d electrons prefers a square,
        so cis and trans differ there even if the input is closer to a tetrahedron.
        """
        if metal not in self._places_of:
            old = _unit(self.given[self.metals[metal]] - self.given[metal])
            orders = np.array(list(permutations(range(len(old)))))
            shapes = [_unit(np.array(each, float))[orders] for each in REGULAR[len(old)]]
            fits = [_alike(old[None], shape) for shape in shapes]
            best = int(np.argmax([fit.max() for fit in fits]))
            moved = _alike(old[None], old[orders]) < TURNED
            if len(old) == 4 and self._d_electrons(metal) == 8:
                first, *_, second = np.sort(fits[0])[-9:][::-1]  # eight orders make the same square
                if first - second > SQUARE:
                    best, moved = 0, np.ones(len(orders), dtype=bool)
            nearest = shapes[best][fits[best].argmax()]
            other = moved & (_alike(nearest[None], nearest[orders]) < TURNED)
            self._places_of[metal] = old[orders[~other]], old[orders[other]]
        return self._places_of[metal]

    def _d_electrons(self, metal):
        """Of a metal in the Lewis structure, in which CO, isocyanides and carbenes are neutral ligands."""
        atom = self.mol.GetAtomWithIdx(int(metal))
        shared = 0.0
        for bond in atom.GetBonds():
            if bond.GetBondType() != DOUBLE or bond.GetOtherAtom(atom).GetSymbol() != "C":
                shared += bond.GetBondTypeAsDouble()
        core = max((n for n in (18, 36, 68) if n < atom.GetAtomicNum()), default=0)
        return round(atom.GetAtomicNum() - core - atom.GetFormalCharge() - shared)

    def _changed(self, x):
        """Has a donor left its place, or a ligand with a fixed orientation turned?

        The arrangement of the donors around a metal is another one if it resembles the places of the
        input more after two or more donors have been exchanged. A square can therefore bend as far
        as a tetrahedron, and an octahedron twist as far as a prism.
        """
        for metal in self.fixed:
            new = _unit(x[self.metals[metal]] - x[metal])
            same, others = self._arrangements(metal)
            if len(others) and _alike(new[None], others).max() > _alike(new[None], same).max():
                return "coordination"
        turn = np.abs(self._turned(self._dihedrals(x, self.torsions_held)))
        return "orientation" if (np.degrees(turn) > self.most).any() else ""

    def _turned(self, angles):
        """Distance of the held torsions from their nearest wanted value."""
        return wrap((angles - self.torsions_wanted) * self.fold) / self.fold

    # New structures -------------------------------------------------------------------------------

    def bounds(self, loose=False):
        """The ligands with the metal and the bounds of all distances to embed them with.

        Within the ligands they are those of RDKit, around the metal they come from the input. Loose
        ones let the ligands take any place around metals that can rearrange.
        """
        if loose not in self._bounds:
            self._bounds[loose] = self._limits(loose)
        return self._bounds[loose]

    def _limits(self, loose):
        x, mol = self.reference, self.mol
        free = Chem.RWMol(self.typed)
        for metal, donors in self.metals.items():
            for d in donors:
                free.RemoveBond(metal, d)
                # RDKit would look for the metal at stereocentres and double bonds of the donors.
                free.GetAtomWithIdx(d).SetChiralTag(Chem.CHI_UNSPECIFIED)
                for bond in free.GetAtomWithIdx(d).GetBonds():
                    bond.SetStereo(Chem.BondStereo.STEREONONE)
        free.RemoveAllConformers()
        free = free.GetMol()
        free.UpdatePropertyCache(False)
        Chem.FastFindRings(free)
        bounds = rdDistGeom.GetMoleculeBoundsMatrix(free)
        path, distance = Chem.GetDistanceMatrix(mol), np.linalg.norm(x[:, None] - x[None], axis=2)
        apart = Chem.GetDistanceMatrix(free) > len(x)  # atoms of different ligands
        fixed = {frozenset(q[1:3]) for q in self.torsions_held}
        turning = {frozenset(q[1:3]) for q in self.q}
        radii = [TABLE.GetRcovalent(e) for e in self.elements]

        def bound(i, j, low, high):
            bounds[min(i, j), max(i, j)], bounds[max(i, j), min(i, j)] = high, low

        def near(i, j, room):
            bound(i, j, distance[i, j] - room, distance[i, j] + room)

        def chain(i, j, k, l):
            """Ends of three bonds, anywhere from cis to trans unless the middle one cannot turn."""
            if frozenset((j, k)) not in turning:
                return near(i, l, 0.4 if frozenset((j, k)) in fixed else 0.15)
            sides = distance[i, j], distance[j, k], distance[k, l]
            angles = _angle(x, i, j, k), _angle(x, j, k, l)
            low, high = (_across(*sides, *angles, turn) for turn in (0, 180))
            bound(i, l, low - 0.1, high + 0.1)

        # Atoms of different ligands can be closer to each other than their van der Waals distance.
        for i, j in zip(*np.nonzero(np.triu(apart, 1))):
            bounds[j, i] *= {4: 0.7, 5: 0.8}.get(int(path[i, j]), 0.9)
        for metal, donors in self.metals.items():
            for d in donors:
                near(metal, d, SLACK)
                moving = {e for e in donors if loose and frozenset((d, e)) in self.movable}
                for e in donors:
                    if e in moving:  # far enough from each other not to count as a new bond
                        sides, least = (distance[metal, d], distance[metal, e]), radii[d] + radii[e]
                        bound(d, e, max(_opposite(*sides, APART), 1.15 * least + 0.1), sum(sides))
                    elif e < d:
                        near(d, e, 0.05)
                for k in self._near(d):
                    if k == metal:
                        continue
                    near(metal, k, 0.08)
                    for e in donors:
                        if e != d and e not in moving and apart[k, e]:
                            chain(k, d, metal, e)
                    for l in self._near(k):
                        if l != d and apart[metal, l] and l not in donors:
                            chain(metal, d, k, l)
        # The input fulfils all bounds. This way they cannot contradict each other.
        first, second = np.triu_indices(len(x), 1)
        actual = distance[first, second]
        bounds[first, second] = np.maximum(bounds[first, second], actual + 0.01)
        bounds[second, first] = np.minimum(bounds[second, first], actual - 0.01)
        if not DistanceGeometry.DoTriangleSmoothing(bounds):
            raise RuntimeError("Contradicting distances")
        return free, bounds

    def embed(self, seed, tries=10):
        """Random structure, or None if twice this number of tries fails.

        With an even seed it has the coordination sphere of the input. With an odd one, the ligands
        take new places around metals that can rearrange.
        """
        free, bounds = self.bounds(loose=bool(self.movable) and seed % 2 == 1)
        params = rdDistGeom.ETKDGv3()
        params.randomSeed = int(seed)
        params.maxIterations = 1
        params.useRandomCoords = True
        params.embedFragmentsSeparately = False
        params.SetBoundsMat(bounds)
        for k in range(2 * tries):
            params.randomSeed = (int(seed) + 7919 * k) % (2**31 - 1)
            # RDKit prefers the usual torsions of the free ligands, but a metal can hold others.
            params.useExpTorsionAnglePrefs = k < tries
            trial = Chem.Mol(free)
            if rdDistGeom.EmbedMolecule(trial, params) < 0:
                continue
            x = self.oriented(trial.GetConformer().GetPositions())
            if x is not None:
                return x
        return None

    def usable(self, orders, canonical):
        """Equivalent numberings that keep the input valid, for example with an axis or a bidentate ligand."""
        x = canonical(self.reference)
        if self.validated(x):
            return orders
        return [(order, sign) for order, sign in orders if not self.validated(x[order] * [1.0, 1.0, sign])]

    def oriented(self, x):
        """The structure or its mirror image, whichever has the stereochemistry of the input.

        Distances do not tell the two apart.
        """
        for y in (x, -x):
            if not self._changed(y) and self._same_stereo(y):
                return y
        return None

    def _same_stereo(self, x):
        mol = self.at(x)
        if self.stereo:
            Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
        return all(mol.GetAtomWithIdx(i).GetChiralTag() == tag for i, tag in self.stereo.items())


class Softened:
    """UFF with springs instead of its repulsion between atoms that are close to each other.

    There, UFF is 10 to 100 times too stiff, along the contact and by its force also across it. An
    optimization that starts with such a Hessian takes much too short steps.
    """

    def __init__(self, system, field, x):
        self.CalcEnergy, self.field = field.CalcEnergy, field
        near, self.force = system.contacts(x)
        self.i, self.j = system.i[near], system.j[near]
        self.usual, self.depth = (a[near] for a in system.repulsion)
        self.length = np.linalg.norm(x[self.i] - x[self.j], axis=1)

    def CalcGrad(self, positions):
        gradient, x = np.array(self.field.CalcGrad(positions)), np.reshape(positions, (-1, 3))
        v = x[self.i] - x[self.j]
        r = np.linalg.norm(v, axis=1)
        ratio = (self.usual / r) ** 6
        pull = self.force * (r - self.length) + 12 * self.depth * (ratio**2 - ratio) / r
        pull = (pull / r)[:, None] * v
        out = gradient.reshape(-1, 3)
        np.add.at(out, self.i, pull)
        np.add.at(out, self.j, -pull)
        return gradient


# Identity ------------------------------------------------------------------------------------


class ComplexIdentity(Identity):
    """Compares complexes without the ends of symmetric groups such as CF3 and C(CH3)3.

    The mean deviation of a large complex hardly notices a small group in another place, so there is
    a limit for each atom as well.
    """

    def __init__(self, system, rmsd=0.25, merge_mirrors=True, max_maps=150000, everywhere=False):
        self.system = system
        self.everywhere = everywhere  # see widened()
        super().__init__(system.mol, rmsd, merge_mirrors, max_maps)
        self.shift = SHIFT
        self._images = None  # see oriented()

    @staticmethod
    def _validate(mol):
        if any(a.GetTotalNumHs() for a in mol.GetAtoms()):
            raise ValueError("all hydrogens must be explicit atoms")

    def _dropped_with(self, atom):
        i = atom.GetIdx()
        for centre, ends in self.system.caps.items():
            if i in ends:
                return centre
        parent = atom.GetNeighbors()[0] if atom.GetAtomicNum() == 1 else None
        if parent is not None and parent.GetIdx() in self.system.metals:
            return None
        return super()._dropped_with(atom)

    @staticmethod
    def _delocalized(mol):
        """Elements and connections are enough to tell which atoms are equivalent."""
        mol = Chem.RWMol(mol)
        for atom in mol.GetAtoms():
            atom.SetFormalCharge(0)
        for bond in mol.GetBonds():
            bond.SetBondType(SINGLE)
        return mol

    def _automorphisms(self, mol, max_maps):
        """Without the bonds to metals that can rearrange, or to all metals.

        Which of two equivalent atoms of a ligand is bound to such a metal is a matter of geometry.

        Three triphenylphosphines have 663,552 maps, but only 1,296 if none exchanges just the two
        sides of a phenyl ring. If there are too many, such rings are compared one by one instead.
        """
        mol = Chem.RWMol(mol)
        bonds = [(m, d) for m, donors in self.system.metals.items() for d in donors]
        for bond in bonds if self.everywhere else self.system.spokes.tolist():
            mol.RemoveBond(*bond)
        try:
            return super()._automorphisms(mol, max_maps)
        except TooManyMaps:
            rings = self._symmetric_rings(mol)
        place = {a: k for k, a in enumerate(self._keep)}
        self.second = {b for pairs in rings for _, b in pairs}
        self.exchanges = [np.array([[place[a], place[b]] for a, b in pairs]) for pairs in rings]
        try:
            return super()._automorphisms(mol, max_maps)
        except TooManyMaps:
            raise ValueError(
                f"The atoms of this complex can be numbered in more than {max_maps:,} equivalent ways, "
                "which is too many to compare its conformers"
            ) from None

    def _symmetric_rings(self, mol):
        """Flat rings that look the same after half a turn, such as phenyl, as pairs of atoms.

        No donor changes its place, because that depends on the other ligands.
        """
        fixed = {*self.system.hands, *self._centres, *(i for bond in self._double for i in bond)}
        kept, found, bound = set(self._keep) - set(self.system.metals), [], set(self._bound)

        def branch(atom, parent):
            """An atom and all that follows it, in a form that is equal for equal branches."""
            after = [n for n in atom.GetNeighbors() if n.GetIdx() != parent]
            return atom.GetAtomicNum(), *sorted(branch(n, atom.GetIdx()) for n in after)

        def kind(i, ring):
            """Of a ring atom and what is attached to it. None if this is more than single atoms."""
            atom, around = mol.GetAtomWithIdx(i), []
            if i in bound:
                return None
            for n in atom.GetNeighbors():
                j = n.GetIdx()
                if j in kept and j not in ring:
                    if j in bound or sum(k.GetIdx() in kept for k in n.GetNeighbors()) > 1:
                        return None
                    around.append((branch(n, i), j))
            return (atom.GetAtomicNum(), atom.GetDegree()), sorted(around)

        for ring in self.system.mol.GetRingInfo().AtomRings():
            flat = all(self.system.mol.GetAtomWithIdx(i).GetHybridization() == FLAT for i in ring)
            if not flat or not kept - fixed >= set(ring):
                continue
            for k in range(len(ring)):
                pairs, turned = [], np.roll(ring, -k).tolist()
                for a, b in zip(turned[1 : (len(ring) + 1) // 2], turned[:0:-1]):
                    first, second = kind(a, ring), kind(b, ring)
                    if first is None or second is None or first[0] != second[0]:
                        break
                    if [n[0] for n in first[1]] != [n[0] for n in second[1]]:
                        break
                    pairs += [(a, b), *((n[1], m[1]) for n, m in zip(first[1], second[1]))]
                else:
                    found.append(pairs)
                    break
        return found

    def _possible(self, x, y, maps):
        if not self.exchanges:
            return super()._possible(x, y, maps)
        apart = (np.linalg.norm(x, axis=1)[:, None] - np.linalg.norm(y, axis=1)) ** 2
        sure = np.setdiff1d(np.arange(len(x)), np.concatenate(self.exchanges))
        return maps[apart[sure, maps[:, sure]].sum(axis=1) <= len(x) * self.rmsd**2 * (1 + 1e-9)]

    def _matches(self, x, ys):
        return super()._matches(x, self._exchanged(x, ys) if self.exchanges else ys)

    def _exchanged(self, x, ys):
        """The structures ys, with the sides of each ring exchanged if this fits x better."""
        first, second = np.concatenate(self.exchanges).T

        def middle(z):  # the same for both choices
            z = z.copy()
            z[..., first, :] = z[..., second, :] = (z[..., first, :] + z[..., second, :]) / 2
            return z

        u, _, vt = np.linalg.svd(np.einsum("ni,mnj->mij", middle(x), middle(ys)))
        u[:, :, 2] *= np.where(np.linalg.det(u @ vt) < 0, -1.0, 1.0)[:, None]
        xs, ys = x @ (u @ vt), ys.copy()
        for i, j in (pairs.T for pairs in self.exchanges):
            turned = ((xs[:, i] - xs[:, j]) * (ys[:, i] - ys[:, j])).sum(axis=(1, 2)) < 0
            here = np.flatnonzero(turned)[:, None]
            ys[here, np.r_[i, j]] = ys[here, np.r_[j, i]]
        return ys

    def degeneracy(self, x):
        return super().degeneracy(x) * 2 ** len(self.exchanges)

    @property
    def _bound(self):
        """All metals and donors."""
        return [i for metal, donors in self.system.metals.items() for i in (metal, *donors)]

    def orders(self, atoms):
        """Only those that keep all bonds to metals, and the places of donors that cannot move."""
        x, metals, atoms, out = self.system.reference, self.system.metals, list(atoms), {}
        spheres = [np.array([m, *metals[m]]) for m in sorted(self.system.fixed)]
        bound, fits = self._bound, {}

        def fit(order, sign):
            if any({*order[donors]} != {*metals[order[m]]} for m, donors in metals.items()):
                return False
            return all(_superposed(x[s], x[order[s]], sign < 0) < 0.5 for s in spheres)

        # Two numberings can agree for the given atoms, while only one of them keeps the sphere.
        for order, sign in super().orders([*atoms, *bound]):
            key = (sign, *order[bound])
            if key not in fits:
                fits[key] = fit(order, sign)
            if fits[key]:
                out.setdefault((sign, *order[atoms]), (order, sign))
        return list(out.values())

    def relabelled(self, x):
        for order, sign in super().orders(self._bound):
            y = np.asarray(x)[order] * [1.0, 1.0, sign]
            if not self.system.validated(y):
                return y
        return None

    def widened(self):
        """This rule with the bonds to all metals left out, or itself if this makes no difference.

        A ligand can have two equivalent arms of which only one is bound. If the metal cannot rearrange,
        the search does not know that they can change places. It takes a structure in which they have
        done so for another compound, and one with both arms close to the metal for two conformers.
        """
        if not self.system.fixed:
            return self
        try:
            wider = ComplexIdentity(self.system, self.rmsd, self.merges_mirrors, everywhere=True)
        except ValueError:  # too many numberings
            return self
        own, others = (len(rule._maps) * 2 ** len(rule.exchanges) for rule in (self, wider))
        return wider if others > own else self

    def oriented(self, x):
        def off(y):
            """Radians by which the held torsions leave the range in which Complex.field lets them turn."""
            turn = np.abs(self.system._turned(self.system._dihedrals(y, self.system.torsions_held)))
            return (turn - np.radians(self.system.room)).max()

        if not self.system.torsions_held or off(x) <= 0:
            return x
        if self._images is None:
            self._images = self.orders(self._bound)
        return min((np.asarray(x)[order] * [1.0, 1.0, sign] for order, sign in self._images), key=off)
