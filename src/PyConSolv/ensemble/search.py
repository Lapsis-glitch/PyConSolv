"""Reproducible organic conformer proposals and within-level clustering."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdDistGeom, rdMolTransforms
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

from PyConSolv.sampling.molecule import System, TARGETS, wrap, embed
from .identity import Identity, DistanceIndex, _odd
from .optimizer import Internal, straight_chains

PLANAR, EVERY_60 = np.array([0.0, np.pi]), np.arange(-2, 4) * np.pi / 3
AMIDE = Chem.MolFromSmarts("[NX3]-!@[CX3]=[O,S]")
# Amines, anilines, hydrazines and the like, which are pyramidal with GFN2 unless amides
AMINE = Chem.MolFromSmarts("[N;X3;+0;!$(N[CX3]=[O,S])]")


def turned(x, atoms, origin, axis, angle):
    """Coordinates after some atoms have turned about a line through the origin."""
    x, axis = np.array(x, dtype=float), axis / np.linalg.norm(axis)
    arm = x[atoms] - origin
    along = np.outer(arm @ axis, axis)
    x[atoms] = origin + along + np.cos(angle) * (arm - along) + np.sin(angle) * np.cross(axis, arm)
    return x


def open_stereo(mol):
    """Does the graph, with explicit H, leave more than one stereoisomer possible?

    Potential stereo elements can be redundant, as in azides, pseudoasymmetric centres and bridged
    rings, where only one arrangement can be built. Ring cis/trans pairs are recognized only without
    explicit H, and the E/Z forms of C=N-H only with them.
    """
    double = Chem.StereoType.Bond_Double

    def unspecified(m):
        found = Chem.FindPotentialStereo(m)
        return [item for item in found if item.specified != Chem.StereoSpecified.Specified]

    explicit, bare = unspecified(mol), Chem.RemoveHs(mol)
    for item in explicit:
        if item.type == double:
            bond = mol.GetBondWithIdx(item.centeredOn)
            for atom in (bond.GetBeginAtom(), bond.GetEndAtom()):
                hydrogens = [n for n in atom.GetNeighbors() if n.GetAtomicNum() == 1]
                if atom.GetAtomicNum() == 7 and hydrogens:
                    return True
    implicit = unspecified(bare)
    if not explicit and not implicit:
        return False
    options = StereoEnumerationOptions(
        onlyUnassigned=True,
        unique=True,
        tryEmbedding=all(item.type != double for item in implicit),
    )
    isomers = EnumerateStereoisomers(bare, options=options)
    return sum(1 for _ in zip(range(2), isomers)) > 1


def diastereomers(mol, samples=12):
    """Number of diastereomers among embedded structures, which should be one.

    RDKit does not see all stereo elements. Examples are the ring in 1-ethylidene-4-methylcyclohexane,
    two such rings joined by a double bond, and spiro compounds. Here every structure is described by
    the sense of all its tetrahedral atoms and planar double bonds. Those of one compound only differ
    by the numbering of equivalent atoms and, if it is achiral, by reflection.
    """
    identity = Identity(mol, merge_mirrors=True)
    keep, flat = set(identity._keep), Chem.HybridizationType.SP2
    centres, bonds, forms = [], [], set()

    def near(atom, *others):
        return [n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() in keep - set(others)]

    for a in mol.GetAtoms():
        inverts = a.GetAtomicNum() == 7 and a.GetDegree() == 3
        if a.GetHybridization() == Chem.HybridizationType.SP3 and len(near(a)) >= 3 and not inverts:
            centres.append((a.GetIdx(), *near(a)[:3]))
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        double = bond.GetBondType() == Chem.BondType.DOUBLE
        if double and a.GetHybridization() == b.GetHybridization() == flat:
            i, j = a.GetIdx(), b.GetIdx()
            if near(a, j) and near(b, i):
                bonds.append((near(a, j)[0], i, j, near(b, i)[0]))
    centres, bonds = np.array(centres, int).reshape(-1, 4), np.array(bonds, int).reshape(-1, 4)
    orders = identity.orders(sorted(keep))
    for seed in range(1, samples + 1):
        x = embed(mol, seed, tries=10)
        if x is None:
            continue
        images = np.array([x[order] * [1.0, 1.0, sign] for order, sign in orders])
        arms = images[:, centres[:, 1:]] - images[:, centres[:, :1]]
        first, i, j, last = np.moveaxis(images[:, bonds], 2, 0)
        axis, u, v = j - i, first - i, last - j
        cis = (np.cross(u, axis) * np.cross(v, axis)).sum(-1)
        senses = np.concatenate([np.linalg.det(arms), cis], axis=1) > 0
        forms.add(min(map(tuple, senses.tolist())))
    return len(forms)


def crowded_biaryl(mol):
    """Whether two aromatic rings joined by a bond carry three or more ortho substituents.

    Such rings cannot turn past each other, so their axis is a stereo element.
    """
    for bond in mol.GetSubstructMatches(Chem.MolFromSmarts("[a]-!@[a]")):
        ortho = [n for i in bond for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() not in bond]
        if sum(sum(m.GetAtomicNum() > 1 for m in n.GetNeighbors()) > 2 for n in ortho) > 2:
            return True
    return False


def load_molecule(options):
    if bool(options.smiles) == bool(options.sdf):
        raise ValueError("Choose exactly one of smiles or sdf")
    if options.sdf:
        supplier = Chem.SDMolSupplier(str(options.sdf), removeHs=False)
        if len(supplier) != 1 or supplier[0] is None or not supplier[0].GetConformer().Is3D():
            raise ValueError("Expected one 3D SDF structure")
        mol = Chem.AddHs(supplier[0], addCoords=True)
    else:
        mol = Chem.MolFromSmiles(options.smiles)
        if mol is None:
            raise ValueError("Invalid SMILES")
        mol = Chem.AddHs(mol)
    allowed = {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}
    if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()) or any(
        a.GetAtomicNum() not in allowed for a in mol.GetAtoms()
    ):
        raise ValueError("This search supports organic molecules only. Metal complexes need --xyz")
    # No reliable axial stereochemistry perception or inversion test in this workflow.
    if crowded_biaryl(mol):
        raise ValueError("Biaryls with three or more ortho substituents require separate stereo handling")
    if mol.HasSubstructMatch(Chem.MolFromSmarts("[*]=[C]=[*]")):
        raise ValueError("Cumulated double bonds require separate stereo handling")
    if any(a.GetAtomicNum() == 7 and a.GetChiralTag() and a.IsInRingSize(3) for a in mol.GetAtoms()):
        raise ValueError("Nitrogen stereocentres in three-membered rings are not supported")
    if any(a.GetAtomicNum() == 15 and a.GetDegree() == 3 and a.GetChiralTag() for a in mol.GetAtoms()):
        raise ValueError("Stereocentres at trivalent phosphorus are not supported")
    Identity._validate(mol)
    if open_stereo(mol):
        raise ValueError(
            "Specify all stereocentres, ring cis/trans relations and E/Z bonds before searching"
        )
    if mol.GetRingInfo().NumRings() and diastereomers(mol) > 1:
        raise ValueError(
            "The input leaves several diastereomers possible that RDKit cannot tell apart, for "
            "example at a spiro atom or at a ring with an exocyclic double bond"
        )
    return mol


class Organic(System):
    """Add OH, SH and NH2 rotors and those across triple bonds, and verify the stereochemistry."""

    most_orders = 2048  # equivalent numberings that the search keeps for each structure
    arms = []  # free donor atoms that could bind to a metal, only in complexes
    patience = 100  # evaluations after which an optimization is given up
    adapts = False  # does a search start with an optimization of the input, to take over its shape?
    vague = False  # can the force field leave slightly different geometries of one conformer?
    watched = False  # do optimizations end early if they will find nothing new?
    persistence = 2  # a search that finds nothing more ends at this multiple of its last discovery
    steps = 300  # of the force field to clean up proposals that keep their torsions
    reachable = ()  # metals and hydrogen atoms that may bind to them
    gentle = False  # do these only lose their clashes, without a step towards a force-field minimum?
    settling = 2000  # most steps of the force field to find a minimum
    sphere_freedom = 0  # ligands that can change their place around a metal
    folds = []  # flat chelate rings as parts for `crank`
    ligands = []  # those that can move around a metal, see Complex.rearranged
    caps = {}  # symmetric groups whose orientation does not matter

    def __init__(self, mol):
        super().__init__(mol)
        self.source, self._internal = mol, None
        self.input_xyz = mol.GetConformer().GetPositions() if mol.GetNumConformers() else None
        self.elements = [a.GetSymbol() for a in mol.GetAtoms()]
        self.identity_atoms = [
            a.GetIdx()
            for a in mol.GetAtoms()
            if a.GetAtomicNum() != 1 or a.GetNeighbors()[0].GetAtomicNum() in (7, 8, 16)
        ]
        self.ez = []
        for b in mol.GetBonds():
            if b.GetStereo() in (
                Chem.BondStereo.STEREOE,
                Chem.BondStereo.STEREOZ,
                Chem.BondStereo.STEREOCIS,
                Chem.BondStereo.STEREOTRANS,
            ):
                a, d = b.GetStereoAtoms()
                cis = b.GetStereo() in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
                self.ez.append(((a, b.GetBeginAtomIdx(), b.GetEndAtomIdx(), d), cis))
        for a in mol.GetAtoms():
            if a.GetAtomicNum() not in (8, 16) or a.GetDegree() != 2:
                continue
            h, c = sorted(a.GetNeighbors(), key=lambda n: n.GetAtomicNum())
            if h.GetAtomicNum() != 1:
                continue
            beside = self._beside(c.GetIdx(), a.GetIdx())
            if beside is not None and not a.GetIsAromatic():
                self.q.append((beside, c.GetIdx(), a.GetIdx(), h.GetIdx()))
        # Exchanging two equivalent branches of an atom, such as the methyl groups of an isopropyl
        # group, gives another structure with the same torsions. These atoms, with all neighbours:
        self.hands, rank = {}, list(Chem.CanonicalRankAtoms(self.mol, breakTies=False))
        self._add_flips(rank)
        self._add_nitrogen()
        self._add_axes()
        self.targets = [self._ideal(q) for q in self.q]
        # Dihedral angles that differ between structures with the same torsions: at bonds that take
        # half a turn, at amines, which can invert, and in rings.
        self.marks = [*self.flips, *self.invertible, *self.wagging]
        for a in self.mol.GetAtoms():
            near = sorted((n.GetIdx() for n in a.GetNeighbors()), key=lambda i: not self.heavy[i])
            types = [rank[i] for i in near if self.heavy[i]]
            inverts = a.GetAtomicNum() == 7 and len(near) == 3
            if a.GetHybridization() != Chem.HybridizationType.SP3 or inverts:
                continue
            if 3 <= len(types) > len(set(types)) and a.GetIdx() not in self.stereo:
                self.hands[a.GetIdx()] = near
        self.ring_freedom, rings = 0, self.mol.GetRingInfo()
        for atoms, bonds in zip(rings.AtomRings(), rings.BondRings()):
            freedom = self._pucker(atoms, bonds)
            self.ring_freedom += freedom
            if freedom:
                self.marks += [tuple(np.roll(atoms, -i)[:4].tolist()) for i in range(len(atoms))]
        self._add_cranks()

    def _beside(self, centre, other):
        """Heavy atom that defines the torsion about the bond between centre and other, or None."""
        near = [n.GetIdx() for n in self.mol.GetAtomWithIdx(centre).GetNeighbors()]
        return next((n for n in near if n != other and self.heavy[n]), None)

    def _ideal(self, rotor):
        """Angles near which the minima of a torsion are expected."""
        if rotor in self.beyond:  # across a triple bond they can be anywhere
            return EVERY_60
        bond = self.mol.GetBondBetweenAtoms(*rotor[1:3])
        if bond.GetBeginAtom().GetIsAromatic() and bond.GetEndAtom().GetIsAromatic():
            return EVERY_60  # biaryls can be planar, twisted or perpendicular
        if bond.GetIsConjugated():  # esters, acids, aryl ethers, dienes
            return PLANAR
        flat = [
            a.GetHybridization() == Chem.HybridizationType.SP2 and a.GetAtomicNum() in (6, 7)
            for a in (bond.GetBeginAtom(), bond.GetEndAtom())
        ]
        return EVERY_60 if any(flat) else TARGETS  # next to flat C or N also at eclipsed angles

    def _turns(self, index):
        bond = self.mol.GetBondWithIdx(index)
        return bond.GetBondType() == Chem.BondType.SINGLE and not bond.GetIsConjugated()

    def _pucker(self, atoms, bonds):
        """Independent puckering coordinates of a ring, roughly its rotatable bonds less three.

        Partly conjugated rings such as those of chromanone and benzodioxane still have one.
        """
        ring = [self.mol.GetAtomWithIdx(i) for i in atoms]
        flat = all(a.GetHybridization() == Chem.HybridizationType.SP2 for a in ring)
        aromatic = all(self.mol.GetBondWithIdx(b).GetIsAromatic() for b in bonds)
        rigid = aromatic or len(ring) < 5 or (flat and len(ring) < 7)
        return max(0 if rigid else 1, sum(map(self._turns, bonds)) - 3)

    def _add_axes(self):
        """Rotors between the two ends of a straight chain, such as in but-2-yne-1,4-diol."""
        self.beyond = {}  # such a rotor -> the atoms that it turns
        for chain in straight_chains(self.mol):
            first, last = chain[0], chain[-1]
            if self.mol.GetBondBetweenAtoms(*chain[:2]).IsInRing():
                continue
            rotor = (self._beside(first, chain[1]), first, last, self._beside(last, chain[-2]))
            if None not in rotor:
                cut = Chem.RWMol(self.mol)
                cut.RemoveBond(chain[-2], last)
                self.q.append(rotor)
                self.beyond[rotor] = [f for f in Chem.GetMolFrags(cut) if last in f][0]

    def rotate(self, x, delta):
        """Change the torsions. RDKit can only turn around bonds, so the others are done here."""
        conformer = self.at(x).GetConformer()
        for quartet, change in zip(self.q, delta, strict=True):
            if quartet in self.beyond:
                x, (_, i, j, _) = conformer.GetPositions(), quartet
                x = turned(x, list(self.beyond[quartet]), x[i], x[j] - x[i], change)
                conformer.SetPositions(x)
            else:
                angle = rdMolTransforms.GetDihedralRad(conformer, *quartet) + float(change)
                rdMolTransforms.SetDihedralRad(conformer, *quartet, angle)
        return conformer.GetPositions()

    def usable(self, orders, canonical):
        """Equivalent numberings of a structure that keep it valid."""
        return orders

    def embed(self, seed, tries=10):
        """Random structure, or None."""
        return embed(self.mol, seed, tries=tries)

    def curvature(self, x):
        """Force field for a starting Hessian at x."""
        mol = self.at(x)
        field = self.field(mol)
        field.molecule = mol  # the force field does not keep it alive
        return field

    def bounds(self):
        """Molecule and distance bounds to embed it with."""
        mol = Chem.Mol(self.mol)
        mol.RemoveAllConformers()
        return mol, rdDistGeom.GetMoleculeBoundsMatrix(mol)

    def oriented(self, x):
        """An embedded structure with the right handedness, or None."""
        return x

    def internal(self, x):
        """Internal coordinates for an optimization that starts at x."""
        if self._internal is None:
            self._internal = Internal(self.mol)
        return self._internal

    def _add_cranks(self):
        """Parts of large rings that can turn about the line through two atoms of the ring.

        Rings of up to seven atoms have few shapes, and new embeddings find these at a lower cost.
        Each part has the ring atoms that turn, all atoms that turn, the other ring atoms, and for both
        atoms on the line its two neighbours in the ring and all atoms attached to it from outside.
        """
        self.cranks, rings = [], self.mol.GetRingInfo()
        for atoms, bonds in zip(rings.AtomRings(), rings.BondRings()):
            if len(atoms) < 8 or not self._pucker(atoms, bonds):
                continue
            for length in range(1, len(atoms) // 2):
                for start in range(len(atoms)):
                    self.cranks += self._part(np.roll(atoms, -start).tolist(), length)

    def _part(self, ring, length):
        """This number of atoms after the first one of a ring as a part for `crank`.

        The list is empty if another ring ties the moving groups to the rest.
        """
        near = [{n.GetIdx() for n in a.GetNeighbors()} for a in self.mol.GetAtoms()]

        def connected(start, removed):
            found, fresh = set(start), list(start)
            while fresh:
                new = near[fresh.pop()] - found - removed
                found |= new
                fresh += new
            return found

        i, *others = ring
        inside, j, outside = others[:length], others[length], others[length + 1 :]
        ends = []
        for end, first, second in ((i, inside[0], outside[-1]), (j, inside[-1], outside[0])):
            attached = connected(near[end] - {first, second}, {end})
            ends.append((end, first, second, sorted(attached)))
        moving = connected(inside[:1], {i, j})
        if moving & set(outside) or any(set(ring) & set(e[3]) for e in ends):
            return []
        return [(inside, sorted(moving), outside, ends)]

    def crank(self, x, part, angle=None, noise=0.0):
        """Turn a part of a ring by an angle or, without one, to the other side of the ring.

        Groups attached to the two atoms on the line keep their place relative to the ring bonds of
        these atoms. All bond lengths and stereocentres therefore stay as they are.
        """

        def frame(x, end, first, second):
            u, v = (x[k] - x[end] for k in (first, second))
            normal = np.cross(u, v)
            along = u / np.linalg.norm(u) + v / np.linalg.norm(v)
            axes = np.array([along, normal, np.cross(along, normal)])
            size = np.linalg.norm(axes, axis=1)
            return axes / size[:, None] if size.min() > 1e-3 else None

        inside, moving, outside, ends = part
        i, j = (x[end[0]] for end in ends)
        if angle is None:
            axis = (j - i) / np.linalg.norm(j - i)
            a, b = (np.cross(axis, x[atoms].mean(axis=0) - i) for atoms in (outside, inside))
            angle = -2 * np.arctan2(np.cross(a, b) @ axis, a @ b)
        y = turned(x, moving, i, j - i, angle + noise)
        for *corner, attached in ends:
            old, new = frame(x, *corner), frame(y, *corner)
            if attached and old is not None and new is not None:
                y[attached] = y[corner[0]] + (x[attached] - x[corner[0]]) @ old.T @ new
        return y

    @property
    def compared(self):
        """Atoms that the fingerprint depends on."""
        return {i for quartet in self.q + self.marks for i in quartet}

    @property
    def even(self):
        """Which entries of the fingerprint does a reflection leave as they are?"""
        return np.zeros(len(self.q) + len(self.marks), dtype=bool)

    def fingerprint(self, x):
        """All torsions, followed by the angles that tell apart structures with equal torsions."""
        conformer = self.at(x).GetConformer()
        angle = rdMolTransforms.GetDihedralRad
        return np.array([angle(conformer, *quartet) for quartet in self.q + self.marks])

    def orientations(self, room=0.0):
        """Torsions that a simulation has to hold, apart from double bonds between nonmetals."""
        return []

    def renumbered(self, x, orders):
        """Fingerprints of a structure whose atoms are taken in several orders."""
        return np.array([self.fingerprint(x[order]) for order in orders])

    def _add_flips(self, rank):
        """Bonds that do not rotate freely, but where half a turn gives another conformer.

        These are amides, and double bonds with two equivalent branches on one end. If the branches
        on the nitrogen of an amide are equivalent as well, half a turn only matters if they consist
        of several heavy atoms, which can be arranged differently, as in a ring.
        """
        self.flips = []  # dihedral quartets

        def other(atom, centre):
            return [n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() != centre]

        def extended(branches, centre):
            atoms = [self.mol.GetAtomWithIdx(i) for i in branches]
            return any(self.heavy[other(a, centre)].any() for a in atoms if other(a, centre))

        for n, c, o in self.mol.GetSubstructMatches(AMIDE):
            near = other(self.mol.GetAtomWithIdx(n), c)
            if len(near) == 2 and (rank[near[0]] != rank[near[1]] or extended(near, n)):
                if frozenset((n, c)) not in {frozenset(q[1:3]) for q in self.flips}:
                    self.flips.append((near[0], n, c, o))
        for bond in self.mol.GetBonds():
            if bond.GetBondType() != Chem.BondType.DOUBLE or bond.IsInRing():
                continue
            a, b = bond.GetBeginAtom(), bond.GetEndAtom()
            for a, b in ((a, b), (b, a)):
                near = other(a, b.GetIdx())
                far = [i for i in other(b, a.GetIdx()) if i in self.identity_atoms]
                if len(near) == 2 and far and rank[near[0]] == rank[near[1]] and extended(near, a.GetIdx()):
                    self.flips.append((near[0], a.GetIdx(), b.GetIdx(), far[0]))
                    break

    def _add_nitrogen(self):
        """Inversion of amines and rotors of NH2 groups.

        Identity distinguishes these arrangements, but no torsion between heavy atoms reaches them.
        If the bond to an NH2 group is conjugated, as in anilines, the group does not rotate freely.
        Half a turn then has the same result as inversion.
        """
        self.invertible = []  # moving atom and mirror plane
        self.wagging = []  # dihedral quartets of conjugated NH2 groups
        for (i,) in self.mol.GetSubstructMatches(AMINE):
            a = self.mol.GetAtomWithIdx(i)
            heavy = [n for n in a.GetNeighbors() if n.GetAtomicNum() > 1]
            hydrogens = [n.GetIdx() for n in a.GetNeighbors() if n.GetAtomicNum() == 1]
            if len(hydrogens) == 1:
                self.invertible.append((hydrogens[0], i, *(n.GetIdx() for n in heavy)))
            elif not hydrogens and not all(b.IsInRing() for b in a.GetBonds()):
                self.invertible.append((i, *(n.GetIdx() for n in heavy)))
            elif len(hydrogens) == 2:
                near = [heavy[0].GetIdx(), *hydrogens]
                beside = self._beside(near[0], i)
                if beside is None:
                    continue
                if self.mol.GetBondBetweenAtoms(i, near[0]).GetIsConjugated():
                    self.invertible.append((i, *near))
                    self.wagging.append((beside, near[0], i, hydrogens[0]))
                else:
                    self.q.append((beside, near[0], i, hydrogens[0]))
                    self.hands[i] = near

    def invert(self, x, centre):
        """Reflect one atom through the plane of three others, which inverts an amine."""
        moving, p, q, r = centre
        x = np.array(x, dtype=float)
        normal = np.cross(x[q] - x[p], x[r] - x[p])
        normal /= np.linalg.norm(normal)
        x[moving] -= 2 * np.dot(x[moving] - x[p], normal) * normal
        return x

    def flip(self, x, quartet):
        """Turn an amide bond or a double bond by 180 degrees."""
        conformer = self.at(x).GetConformer()
        angle = rdMolTransforms.GetDihedralRad(conformer, *quartet)
        rdMolTransforms.SetDihedralRad(conformer, *quartet, angle + np.pi)
        return conformer.GetPositions()

    def tidy(self, x, drift=5.0, force=200.0, steps=60):
        """Remove clashes with the force field while no torsion moves more than drift degrees."""
        mol = self.at(x)
        field = self.field(mol)
        field.Initialize()
        for quartet, angle in zip(self.q, np.degrees(self.angles(x))):
            low, high = float(angle) - drift, float(angle) + drift
            field.MMFFAddTorsionConstraint(*quartet, False, low, high, force)
        field.Minimize(maxIts=steps, forceTol=0.05, energyTol=1e-3)
        x = mol.GetConformer().GetPositions()
        return x if np.isfinite(x).all() else None

    def strain(self, x):
        """Force-field energy without electrostatics, which is only high if atoms clash."""
        mol = self.at(x)
        terms = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        terms.SetMMFFEleTerm(False)
        return AllChem.MMFFGetMoleculeForceField(mol, terms).CalcEnergy()

    def check(self, x):
        x = np.asarray(x, dtype=float)
        issue = super().check(x)
        if issue:
            return issue
        for idx in self.stereo:
            neighbours = [a.GetIdx() for a in self.mol.GetAtomWithIdx(idx).GetNeighbors()]
            if len(neighbours) >= 3:
                v = x[neighbours[:3]] - x[idx]
                if abs(np.linalg.det(v / np.linalg.norm(v, axis=1)[:, None])) < 0.1:
                    return "flat_stereocentre"
        if self.ez:
            mol = self.at(x)
            for quartet, cis in self.ez:
                angle = rdMolTransforms.GetDihedralRad(mol.GetConformer(), *quartet)
                if (1 if cis else -1) * np.cos(angle) < 0.5 or not np.isfinite(angle):
                    return "double_bond_stereo"
        return ""

    def validated(self, x):
        x = np.asarray(x, dtype=float)
        issue = self.check(x)
        if issue:
            return issue
        # Reject covalent-scale contacts at previously unbonded atom pairs.
        d = np.linalg.norm(x[self.i] - x[self.j], axis=1)
        if np.any((d < 1.15 * self.length) & self._unbonded()):
            return "new_bond"
        return ""

    def _unbonded(self):
        return ~self.bond


class Numberings:
    """Equivalent ways to number the atoms of a structure.

    `canonical` numbers a structure so that all atoms of `Organic.hands` have the same handedness.
    Otherwise two different conformers could have the same torsions. `orders` are the numberings that
    keep this, each with a sign that is -1 if the structure must also be reflected.
    """

    def __init__(self, system, identity):
        self.system, self.hands = system, system.hands
        used = sorted(system.compared)
        ends = {n for near in self.hands.values() for n in near if system.heavy[n]}
        place = {centre: k for k, centre in enumerate(self.hands)}
        self.orders, self.exchanges, flips, images, seen = [], [], [], [], set()
        for order, sign in identity.orders(sorted({*used, *ends, *self.hands})):
            flip = [_odd([order[n] for n in near], self.hands[order[c]]) for c, near in self.hands.items()]
            if sign > 0:
                self.exchanges.append(order)
                flips.append(flip)
                images.append([place[order[c]] for c in self.hands])
            key = (sign, *order[used])
            if key not in seen and all(f == (sign < 0) for f in flip):
                seen.add(key)
                self.orders.append((order, sign))
        if len(self.orders) > system.most_orders:
            # A structure in one of the other numberings is not recognized before its optimization.
            same = [sign > 0 and (order == np.arange(len(order))).all() for order, sign in self.orders]
            others = np.random.default_rng(0).permutation(np.flatnonzero(~np.array(same)))
            chosen = [same.index(True), *sorted(others[: system.most_orders - 1])]
            self.orders = [self.orders[i] for i in chosen]
        self.flips, self.images = np.array(flips, bool), np.array(images, int)
        self.orders = system.usable(self.orders, self.canonical)
        # A numbering and its mirror image share their angles, except for the sign.
        distinct = {order.tobytes(): order for order, _ in self.orders}
        self.distinct, place = list(distinct.values()), {key: k for k, key in enumerate(distinct)}
        self.which = [place[order.tobytes()] for order, _ in self.orders]
        self.signs = np.where(system.even, 1.0, [[float(sign)] for _, sign in self.orders])

    def canonical(self, x):
        x = np.asarray(x, dtype=float)
        left = [np.linalg.det(x[near[:3]] - x[c]) < 0 for c, near in self.hands.items()]
        if any(left):
            fits = (self.flips == np.array(left)[self.images]).all(axis=1)
            if fits.any():
                return x[self.exchanges[int(fits.argmax())]]
        return x

    def copy(self, x, k):
        """A canonical structure in another of the equivalent numberings."""
        order, sign = self.orders[k]
        return np.asarray(x)[order] * [1.0, 1.0, sign]

    def fingerprints(self, x):
        """Fingerprints of a canonical structure in all equivalent numberings."""
        return self.signs * self.system.renumbered(np.asarray(x), self.distinct)[self.which]


def grouped(records, identity, tolerance=np.inf):
    """Lowest-energy representative and all member IDs under deterministic greedy assignment.

    Structures further apart in energy than the tolerance are never merged.
    """
    groups = []
    index = DistanceIndex(identity)
    for r in sorted((r for r in records if "energy" in r), key=lambda r: (r["energy"], r["id"])):
        for j in index.candidates(r["x"], len(groups)):
            rep = groups[j]
            if r["energy"] - rep["energy"] < tolerance and identity.equivalent(rep["x"], r["x"]):
                rep["members"].append(r["id"])
                break
        else:
            groups.append(dict(r, members=[r["id"]]))
            index.add(r["x"])
    return groups


def choose_parent(archive, u, v, policy):
    if u < 0.2:
        return None
    energies = np.array([a["energy"] for a in archive])
    ids = np.where(energies <= energies.min() + 3)[0]
    if u < 0.4 or policy == "uniform":
        return archive[ids[int(v * len(ids))]]
    weights = np.exp(-(energies[ids] - energies.min()) / 0.75)
    cdf = np.cumsum(weights)
    return archive[ids[np.searchsorted(cdf, v * cdf[-1])]]


def supplied_proposals(system, path):
    """External proposals must keep all atom indices including explicit H."""
    if path is None:
        return []

    def indexed_graph(m):
        return (
            tuple(
                (a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsotope(), a.GetNumRadicalElectrons())
                for a in m.GetAtoms()
            ),
            sorted(
                (
                    min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                    max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                    b.GetBondTypeAsDouble(),
                )
                for b in m.GetBonds()
            ),
        )

    graph = indexed_graph(system.mol)
    result = []
    for i, mol in enumerate(Chem.SDMolSupplier(str(path), removeHs=False)):
        if mol is None or not mol.GetConformer().Is3D() or indexed_graph(mol) != graph:
            raise ValueError(
                f"External proposal {i} must be 3D with the same explicit-H indexed graph"
            )
        result.append(mol.GetConformer().GetPositions())
    if not result:
        raise ValueError("No external proposals")
    return result


def proposals(system, identity, options, cached):
    rng = np.random.default_rng(options.seed)
    fraction = options.embed_fraction
    if fraction is None:
        fraction = system.ring_freedom / max(1, system.ring_freedom + len(system.q))
    archive = []
    index = DistanceIndex(identity)
    draws = []
    generation = 0
    supplied = supplied_proposals(system, options.proposals_sdf)
    offset = int(bool(options.sdf))
    if len(supplied) + offset > options.attempts:
        raise ValueError("Increase attempts to cover all supplied structures")
    for i in range(options.attempts):
        tag = f"mmff-{i:06}"
        parent = None
        if i == 0 and options.sdf:
            kind, x = "supplied", system.input_xyz
        elif 0 <= i - offset < len(supplied):
            kind, x = "external", supplied[i - offset]
        elif not archive or not system.q or options.policy == "etkdg" or rng.random() < fraction:
            kind = "etkdg"
            x = system.embed(int(rng.integers(1, 2**31 - 1)))
        else:
            u, v = rng.random(2)
            parent = choose_parent(archive, u, v, options.policy)
            if parent is None:
                kind = "staggered"
                delta = wrap(rng.choice(TARGETS, len(system.q)) - system.angles(template))
                x = system.rotate(template, delta)
            elif (
                options.policy
                in ("flow", "mixture", "shuffled", "harmonic", "marginal", "resample")
                and i >= options.attempts // 3
                and u >= 0.6
                and len(archive) >= 3
            ):
                if not draws:
                    from .flow import draw_batch

                    seed = int(
                        np.random.SeedSequence([options.seed, 718, generation]).generate_state(1)[0]
                    )
                    generation += 1

                    def fit():
                        return dict(
                            angles=draw_batch(system, archive, options.policy, seed, 32).tolist()
                        )

                    model = cached(
                        f"model-{generation:06}",
                        dict(training=[r["id"] for r in archive], seed=seed),
                        fit,
                    )
                    draws = list(reversed(model["angles"]))
                kind = options.policy
                base = np.asarray(parent["x"])
                x = system.rotate(base, wrap(np.array(draws.pop()) - system.angles(base)))
            else:
                kind = "local"
                x = system.rotate(
                    np.array(parent["x"]), wrap(rng.normal(0, np.pi / 3, len(system.q)))
                )

        def relax():
            if x is None:
                return dict(error="embedding")
            raw = np.asarray(x).tolist()
            try:
                if kind in {"external", "supplied"} and system.validated(x):
                    return dict(raw=raw, error="input_" + system.validated(x))
                start = np.asarray(x)
                if kind not in {"external", "supplied"} and system.check(start) == "clash":
                    start = system.tidy(start)
                    if start is None:
                        return dict(raw=raw, error="clash")
                result = system.relax(start, steps=2000)
                reason = result.reason or system.validated(result.x)
                if reason:
                    return dict(raw=raw, error=reason)
                return dict(
                    raw=raw, x=result.x.tolist(), energy=result.energy, residual=result.residual
                )
            except (RuntimeError, ValueError) as e:
                return dict(raw=raw, error=str(e))

        row = cached(tag, dict(proposal=kind, parent=parent["id"] if parent else None), relax)
        if "energy" in row:
            if not archive:
                template = np.array(row["x"])
            for j in index.candidates(row["x"], len(archive)):
                old = archive[j]
                if identity.equivalent(old["x"], row["x"]):
                    if old["energy"] > row["energy"]:
                        archive[j] = row
                        index.add(row["x"], j)
                    break
            else:
                archive.append(row)
                index.add(row["x"])
        yield row


def promote(groups, limit, diversity, system):
    """Reserve part of the budget for structurally distinct representatives."""
    if not limit or len(groups) <= limit:
        return list(groups)
    n = max(1, limit - int(limit * diversity))
    if n == limit:
        return groups[:n]
    # Internal distances are rotation invariant. Resolve ties by the prior energy order.
    from scipy.spatial.distance import pdist, cdist

    features = np.array([pdist(np.asarray(r["x"])[system.identity_atoms]) for r in groups])
    keep = list(range(n))
    distance = cdist(features, features[:n]).min(axis=1)
    while len(keep) < limit:
        distance[keep] = -1.0
        j = int(distance.argmax())
        keep.append(j)
        distance = np.minimum(distance, cdist(features, features[j : j + 1]).ravel())
    return [groups[j] for j in keep]


def direct_grid(system, template, seed, budget):
    """Sample unique torsion tuples without enumerating the full Cartesian product."""
    from random import Random

    if not budget:
        return
    n = len(system.q)
    if not n:
        raise ValueError("No torsions available for a direct grid")
    # Partial Fisher-Yates with a sparse mapping also works for > 40 rotors.
    rng = Random(f"grid-{seed}")
    remap = {}
    base = np.asarray(template["x"])
    angles = system.angles(base)
    size = 3**n
    for i in range(min(budget, size)):
        j = rng.randrange(i, size)
        code = remap.get(j, j)
        remap[j] = remap.get(i, i)
        digits = []
        for _ in range(n):
            code, digit = divmod(code, 3)
            digits.append(digit)
        x = system.rotate(base, wrap(TARGETS[digits] - angles))
        yield dict(
            id=f"grid-{i:06}",
            parent=template["id"],
            proposal="direct-grid",
            digits=digits,
            raw=x.tolist(),
        )
