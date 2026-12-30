"""Conformer identity test: symmetry-aware RMSD over heavy atoms and polar H (on O, N, S)."""

import numpy as np
from rdkit import Chem
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

POLAR = {7, 8, 16}
MAX_XH_TURN = 40.0  # degrees an X-H bond may rotate after global superposition
MIN_PYRAMID = 0.35  # |triple product| of unit bond vectors above which a centre is non-planar
CW, CCW = Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW
CIS = {Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS}
TRANS = {Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS}


class TooManyMaps(RuntimeError):
    """A molecule with too many equivalent numberings to list them."""


def _odd(source, target):
    """True if reordering source into target is an odd permutation."""
    order = [target.index(a) for a in source]
    return sum(a > b for i, a in enumerate(order) for b in order[i + 1 :]) % 2 == 1


class Identity:
    """Decide whether two geometries of one molecule are the same conformer.

    mol must be sanitized, with explicit H and its stereo assigned. Energies are the caller's concern.
    Rotations of H on atoms other than O, N, S are ignored by design.

    With merge_mirrors a conformer and its mirror image count as one, provided that the molecule is
    achiral. The mirror image of a chiral molecule is a different compound and never merged. Stereo
    that RDKit cannot encode (e.g. allene axes) is not detected, so do not use merge_mirrors for such
    molecules.
    """

    exchanges = ()  # equivalent sides of rings that are not part of the maps, only in complexes
    second = frozenset()  # all atoms on the second one of these sides

    def __init__(self, mol, rmsd=0.25, merge_mirrors=False, max_maps=2048):
        if not (np.isfinite(rmsd) and rmsd > 0):
            raise ValueError("rmsd must be positive and finite")
        if max_maps < 1:
            raise ValueError("max_maps must be at least 1")
        self._validate(mol)
        self.natoms, self.rmsd = mol.GetNumAtoms(), float(rmsd)

        work = Chem.Mol(mol)
        for atom in work.GetAtoms():
            atom.SetAtomMapNum(0)  # map numbers must not make equivalent atoms distinct
        # Drops spurious tags; unlike a forced AssignStereochemistry it needs no bond directions for E/Z.
        Chem.FindPotentialStereo(work, cleanIt=True)
        self._read_stereo(work)

        self._keep, self._dropped = [], {}  # _dropped: heavy atom -> its non-polar H
        self.shift = None  # largest distance that one atom may have moved, if there is a limit
        for atom in work.GetAtoms():
            owner = self._dropped_with(atom)
            if owner is None:
                self._keep.append(atom.GetIdx())
            else:
                self._dropped.setdefault(owner, []).append(atom.GetIdx())
        # An atom that is left out can have hydrogens itself. They follow it.
        self._dropped = dict(sorted(self._dropped.items(), key=lambda d: d[0] not in self._keep))
        # Improper maps invert every stereocentre, so they relate a geometry to a reflected one.
        self._proper, self._improper = self._automorphisms(self._delocalized(work), max_maps)
        if not merge_mirrors:
            self._improper = self._improper[:0]
        self._maps = np.unique(np.concatenate([self._proper, self._improper]), axis=0)

        pos = {a: i for i, a in enumerate(self._keep)}
        xh, pyramids = [], []
        for a, i in pos.items():
            atom = work.GetAtomWithIdx(a)
            near = [pos[n.GetIdx()] for n in atom.GetNeighbors() if n.GetIdx() in pos]
            if atom.GetAtomicNum() == 1:
                xh.append((near[0], i))
            elif len(near) >= 3:
                pyramids.append([i] + near[:3])
        self._xh = np.array(xh, dtype=int).reshape(-1, 2)
        self._pyramids = np.array(pyramids, dtype=int).reshape(-1, 4)

    @staticmethod
    def _validate(mol):
        if mol is None or mol.GetNumAtoms() == 0 or len(Chem.GetMolFrags(mol)) != 1:
            raise ValueError("a single connected molecule is required")
        atoms = list(mol.GetAtoms())
        if Chem.GetFormalCharge(mol) or any(a.GetNumRadicalElectrons() for a in atoms):
            raise ValueError("only neutral closed-shell molecules are supported")
        if any(a.GetAtomicNum() == 0 or a.GetIsotope() for a in atoms):
            raise ValueError("dummy atoms and isotope labels are not supported")
        if any(a.GetTotalNumHs() for a in atoms):
            raise ValueError("all hydrogens must be explicit atoms")
        if any(
            a.GetAtomicNum() == 1
            and (a.GetDegree() != 1 or a.GetNeighbors()[0].GetAtomicNum() == 1)
            for a in atoms
        ):
            raise ValueError("each H must be bonded to exactly one heavy atom")

    def _read_stereo(self, mol):
        self._centres, self._double = {}, {}
        for atom in mol.GetAtoms():
            tag, a = atom.GetChiralTag(), atom.GetIdx()
            if tag in (CW, CCW):  # tags refer to the order of the atom's bonds
                self._centres[a] = (tag == CW, [b.GetOtherAtomIdx(a) for b in atom.GetBonds()])
            elif tag != Chem.ChiralType.CHI_UNSPECIFIED:
                raise ValueError(f"unsupported chiral tag {tag} on atom {a}")
        for bond in mol.GetBonds():
            stereo = bond.GetStereo()
            if "ATROP" in str(stereo):
                raise ValueError("atropisomer bond stereo is not supported")
            if stereo in CIS or stereo in TRANS:
                a, b, refs = (
                    bond.GetBeginAtomIdx(),
                    bond.GetEndAtomIdx(),
                    list(bond.GetStereoAtoms()),
                )
                if len(refs) != 2:
                    raise ValueError(f"double bond {a}-{b} lacks stereo reference atoms")
                self._double[a, b] = (stereo in CIS, refs[0], refs[1])
                self._double[b, a] = (stereo in CIS, refs[1], refs[0])

    def _dropped_with(self, atom):
        """Index of the atom that a non-polar H belongs to, or None for atoms that are compared."""
        parent = atom.GetNeighbors()[0] if atom.GetAtomicNum() == 1 else None
        return None if parent is None or parent.GetAtomicNum() in POLAR else parent.GetIdx()

    @staticmethod
    def _delocalized(mol):
        """Give atoms that differ only by resonance, such as both nitro oxygens, the same type."""
        mol, alike = Chem.RWMol(mol), set()
        for bond in mol.GetBonds():
            if bond.GetBondType() != Chem.BondType.DOUBLE:
                continue
            ends = bond.GetBeginAtom(), bond.GetEndAtom()
            for centre, x in (ends, ends[::-1]):
                for other in centre.GetBonds():
                    y = other.GetOtherAtom(centre)
                    if (
                        other.GetBondType() == Chem.BondType.SINGLE
                        and x.GetAtomicNum() == y.GetAtomicNum()
                        and x.GetDegree() == y.GetDegree()
                        and x.GetFormalCharge() - y.GetFormalCharge() == 1
                    ):
                        alike.update((centre.GetIdx(), a.GetIdx()) for a in (x, y))
        for centre, a in alike:
            mol.GetAtomWithIdx(a).SetFormalCharge(0)
            mol.GetBondBetweenAtoms(centre, a).SetBondType(Chem.BondType.ONEANDAHALF)
        return mol

    def _automorphisms(self, mol, max_maps):
        """Symmetry maps that keep, and maps that invert, the assigned stereochemistry."""
        graph, pos, labels = Chem.RWMol(), {a: i for i, a in enumerate(self._keep)}, {}

        def left_out(a):
            """Kinds of the atoms that are left out with atom a, such as those of CH3 or CF3."""
            atoms = self._dropped.get(a, ())
            return tuple(sorted((mol.GetAtomWithIdx(d).GetAtomicNum(), left_out(d)) for d in atoms))

        for a in self._keep:
            atom = mol.GetAtomWithIdx(a)
            key = (
                atom.GetAtomicNum(),
                atom.GetDegree(),
                atom.GetFormalCharge(),
                left_out(a),
                a in self.second,
            )
            node = Chem.Atom(6)
            node.SetIsotope(labels.setdefault(key, len(labels) + 1))  # isotope used as atom class
            graph.AddAtom(node)
        for bond in mol.GetBonds():
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if a in pos and b in pos:
                graph.AddBond(pos[a], pos[b], bond.GetBondType())
        graph = graph.GetMol()
        Chem.FastFindRings(graph)
        maps = graph.GetSubstructMatches(graph, uniquify=False, maxMatches=max_maps + 1)
        if len(maps) > max_maps:
            raise TooManyMaps(f"more than max_maps={max_maps} symmetry maps")
        proper = [m for m in maps if self._keeps_stereo(m)]
        improper = [m for m in maps if self._keeps_stereo(m, inverted=True)]
        if not proper:
            raise RuntimeError("symmetry enumeration did not return the identity map")
        return tuple(np.array(m, dtype=int).reshape(-1, len(self._keep)) for m in (proper, improper))

    def _keeps_stereo(self, match, inverted=False):
        """Does the map keep every tetrahedral centre, or invert every one? E/Z is always kept."""
        if not self._centres and not self._double:
            return True
        full = {a: self._keep[j] for a, j in zip(self._keep, match)}
        for a, hydrogens in self._dropped.items():
            full.update(zip(hydrogens, self._dropped[full[a]]))
        for a, (clockwise, near) in self._centres.items():
            image = self._centres.get(full[a])
            if image is None:
                return False
            if (clockwise ^ image[0] ^ inverted) != _odd([full[n] for n in near], image[1]):
                return False
        for (a, b), (cis, s, t) in self._double.items():
            image = self._double.get((full[a], full[b]))
            if image is None or (cis ^ (full[s] != image[1]) ^ (full[t] != image[2])) != image[0]:
                return False
        return True

    def _coords(self, xyz):
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (self.natoms, 3) or not np.isfinite(xyz).all():
            raise ValueError(f"coordinates must be finite with shape ({self.natoms}, 3)")
        xyz = xyz[self._keep]
        return xyz - xyz.mean(axis=0)

    def _handedness(self, xyz):
        bonds = xyz[..., self._pyramids[:, 1:], :] - xyz[..., self._pyramids[:, :1], :]
        return np.linalg.det(
            bonds / np.maximum(np.linalg.norm(bonds, axis=-1, keepdims=True), 1e-9)
        )

    @property
    def merges_mirrors(self):
        return len(self._improper) > 0

    @property
    def reflectable(self):
        """Is the plain reflection of a geometry a valid, equivalent geometry of the molecule?"""
        return self.merges_mirrors and not self._centres

    def equivalent(self, x, y):
        """True if one symmetry map satisfies the RMSD, X-H direction and pyramid checks together."""
        x, y = self._coords(x), self._coords(y)
        if self._matches(x, y[self._possible(x, y, self._proper)]).any():
            return True
        if not self.merges_mirrors:
            return False
        return bool(self._matches(-x, y[self._possible(x, y, self._improper)]).any())

    def _possible(self, x, y, maps):
        """The maps under which the atoms are about equally far from the centre of the molecule.

        A superposition moves no atom by less than this distance changes, so no other map can fulfil
        the RMSD limit. This saves most of the time if a molecule has thousands of maps.
        """
        if len(maps) < 100:
            return maps
        apart = (np.linalg.norm(x, axis=1)[:, None] - np.linalg.norm(y, axis=1)) ** 2
        least = apart[np.arange(len(x)), maps].sum(axis=1)
        return maps[least <= len(x) * self.rmsd**2 * (1 + 1e-9)]

    def degeneracy(self, x):
        """Number of distinguishable geometries, with atoms labelled, that this class stands for.

        A chiral conformer of an achiral molecule counts twice, and an asymmetric arrangement of a
        symmetric molecule counts once per symmetry map. Boltzmann weights need this factor.
        """
        x = self._coords(x)
        same = self._matches(x, x[self._proper]).sum()
        if self.merges_mirrors:
            same += self._matches(-x, x[self._improper]).sum()
        return round((len(self._proper) + len(self._improper)) / same)

    def orders(self, atoms):
        """Atom orders that turn a geometry into an equivalent one, each with a sign.

        The sign is -1 if the geometry must also be reflected. Orders that differ only for other
        than the given atoms are listed once.
        """
        keep, out = np.array(self._keep), []
        if not set(atoms) <= set(self._keep):  # maps say nothing about hydrogens on carbon
            return [(np.arange(self.natoms), 1)]
        hydrogens = np.zeros((self.natoms, max(map(len, self._dropped.values()), default=0)), int)
        for a, attached in self._dropped.items():
            hydrogens[a, : len(attached)] = attached
        for maps, sign in ((self._proper, 1), (self._improper, -1)):
            orders = np.tile(np.arange(self.natoms), (len(maps), 1))
            orders[:, keep] = keep[maps]
            for a, attached in self._dropped.items():
                orders[:, attached] = hydrogens[orders[:, a], : len(attached)]
            _, first = np.unique(orders[:, list(atoms)], axis=0, return_index=True)
            out += [(orders[k], sign) for k in np.sort(first)]
        return out

    def relabelled(self, x):
        """A valid structure that differs from x only in the names of equivalent atoms, or None.

        In complexes, equivalent ligands can change places during an optimization.
        """
        return None

    def widened(self):
        """This rule with all equivalent numberings. The search of complexes leaves some of them out."""
        return self

    def oriented(self, x):
        """x in the equivalent numbering, or as the mirror image, that resembles the input most.

        In complexes, this concerns ligands that a double bond to the metal keeps in one orientation.
        """
        return x

    def _matches(self, x, ys):
        u, _, vt = np.linalg.svd(np.einsum("ni,mnj->mij", x, ys))
        u[:, :, 2] *= np.where(np.linalg.det(u @ vt) < 0, -1.0, 1.0)[
            :, None
        ]  # proper rotations only
        xs = x @ (u @ vt)
        moved = ((xs - ys) ** 2).sum(axis=2)
        ok = np.sqrt(moved.mean(axis=1)) <= self.rmsd
        if self.shift:
            ok &= moved.max(axis=1) <= self.shift**2
        if not ok.any():
            return ok
        # A flipped OH is diluted in the RMSD of a large molecule, so test each X-H direction.
        p, q = (c[:, self._xh[:, 1]] - c[:, self._xh[:, 0]] for c in (xs, ys))
        lengths = np.linalg.norm(p, axis=2) * np.linalg.norm(q, axis=2)
        ok &= ((p * q).sum(axis=2) >= np.cos(np.radians(MAX_XH_TURN)) * lengths).all(axis=1)
        # Likewise an inverted centre (amine N, or stereo left unspecified in the graph).
        hx, hy = self._handedness(x), self._handedness(ys)
        inverted = (hx * hy < 0) & (np.minimum(abs(hx), abs(hy)) > MIN_PYRAMID)
        return ok & ~inverted.any(axis=1)


class DistanceIndex:
    """Conservative rejection filter. Final assignment still requires Identity.equivalent.

    A superposition moves no atom by less than its distance from the centre changes. The first test
    compares these distances in sorted order, separately for each set of equivalent atoms, because no
    map gives smaller changes. The second one compares the distances between all pairs of n atoms for
    each map. The sum of their squared changes cannot exceed n times the sum of squared positional
    changes, by reverse triangle inequality and the centered pairwise sum-of-squares identity.
    """

    MOST = 65536  # lengths in the second test. With more maps, it takes longer than it saves

    def __init__(self, identity):
        self.identity, self.size = identity, 0
        n, maps = len(identity._keep), identity._maps
        alike = np.zeros((n, n), dtype=bool)
        for i in range(n):
            alike[i, maps[:, i]] = True
        sure = np.arange(n)
        for pairs in identity.exchanges:
            alike[pairs[:, 0], pairs[:, 1]] = True
            sure = np.setdiff1d(sure, pairs)
        self.kind = connected_components(alike, directed=False)[1]
        self.i, self.j = (sure[k] for k in np.triu_indices(len(sure), 1))
        self.pairwise = 0 < len(maps) * len(self.i) <= self.MOST
        self.moved = n * identity.rmsd**2 * (1 + 1e-9)
        self.changed = len(sure) * self.moved
        self.coords, self.radii = np.zeros((64, n, 3)), np.zeros((64, n))

    def _sorted(self, coords):
        radii = np.linalg.norm(coords, axis=1)
        return radii[np.lexsort((radii, self.kind))]

    def add(self, x, index=None):
        if index is None:
            index = self.size
            self.size += 1
            if self.size > len(self.radii):
                self.coords = np.concatenate([self.coords, np.zeros_like(self.coords)])
                self.radii = np.concatenate([self.radii, np.zeros_like(self.radii)])
        self.coords[index] = coords = self.identity._coords(x)
        self.radii[index] = self._sorted(coords)

    def candidates(self, x, size, among=None):
        """Indices below size, or among the given ones, that may be equivalent to x."""
        among = np.arange(size) if among is None else among
        if not len(among):
            return among
        coords = self.identity._coords(x)
        apart = (self.radii[among] - self._sorted(coords)) ** 2
        close = apart.sum(axis=1) <= self.moved
        if self.identity.shift:
            close &= apart.max(axis=1) <= self.identity.shift**2 * (1 + 1e-9)
        among = among[close]
        if len(among) < 2 or not self.pairwise:
            return among
        known, probe = (
            np.linalg.norm(z[:, self.i] - z[:, self.j], axis=2)
            for z in (self.coords[among], coords[self.identity._maps])
        )
        return among[cdist(known, probe, "sqeuclidean").min(axis=1) <= self.changed]
