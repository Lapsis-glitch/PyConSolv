"""Conformer identity test: symmetry-aware RMSD over heavy atoms and polar H (on O, N, S)."""

import numpy as np
from rdkit import Chem

POLAR = {7, 8, 16}
MAX_XH_TURN = 40.0  # degrees an X-H bond may rotate after global superposition
MIN_PYRAMID = 0.35  # |triple product| of unit bond vectors above which a centre is non-planar
CW, CCW = Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW
CIS = {Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS}
TRANS = {Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS}


def _odd(source, target):
    """True if reordering source into target is an odd permutation."""
    order = [target.index(a) for a in source]
    return sum(a > b for i, a in enumerate(order) for b in order[i + 1 :]) % 2 == 1


class Identity:
    """Decide whether two geometries of one molecule are the same conformer.

    mol must be sanitized, with explicit H and its stereo assigned. Energies are the caller's concern.
    Rotations of H on atoms other than O, N, S are ignored by design. Stereo that RDKit cannot
    encode (e.g. allene axes) is not detected, so do not use merge_mirrors for such molecules.
    """

    def __init__(self, mol, rmsd=0.25, merge_mirrors=False, max_maps=512):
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
        if merge_mirrors and self._centres:
            raise ValueError("merge_mirrors is invalid with specified stereogenic atoms")
        self._signs = (1.0, -1.0) if merge_mirrors else (1.0,)

        self._keep, self._dropped = [], {}  # _dropped: heavy atom -> its non-polar H
        for atom in work.GetAtoms():
            parent = atom.GetNeighbors()[0] if atom.GetAtomicNum() == 1 else None
            if parent is None or parent.GetAtomicNum() in POLAR:
                self._keep.append(atom.GetIdx())
            else:
                self._dropped.setdefault(parent.GetIdx(), []).append(atom.GetIdx())
        self._maps = self._automorphisms(work, max_maps)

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

    def _automorphisms(self, mol, max_maps):
        """Preserve formal charges, bond orders and assigned stereochemistry."""
        graph, pos, labels = Chem.RWMol(), {a: i for i, a in enumerate(self._keep)}, {}
        for a in self._keep:
            atom = mol.GetAtomWithIdx(a)
            key = (
                atom.GetAtomicNum(),
                atom.GetDegree(),
                atom.GetFormalCharge(),
                len(self._dropped.get(a, ())),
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
            raise RuntimeError(f"more than max_maps={max_maps} symmetry maps")
        maps = [m for m in maps if self._keeps_stereo(m)]
        if not maps:
            raise RuntimeError("symmetry enumeration did not return the identity map")
        return np.array(maps, dtype=int)

    def _keeps_stereo(self, match):
        full = {a: self._keep[j] for a, j in zip(self._keep, match)}
        for a, hydrogens in self._dropped.items():
            full.update(zip(hydrogens, self._dropped[full[a]]))
        for a, (clockwise, near) in self._centres.items():
            image = self._centres.get(full[a])
            if image is None or (clockwise ^ image[0]) != _odd([full[n] for n in near], image[1]):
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

    def equivalent(self, x, y):
        """True if one symmetry map satisfies the RMSD, X-H direction and pyramid checks together."""
        x, ys = self._coords(x), self._coords(y)[self._maps]
        return any(self._matches(sign * x, ys) for sign in self._signs)

    def _matches(self, x, ys):
        u, _, vt = np.linalg.svd(np.einsum("ni,mnj->mij", x, ys))
        u[:, :, 2] *= np.where(np.linalg.det(u @ vt) < 0, -1.0, 1.0)[
            :, None
        ]  # proper rotations only
        xs = x @ (u @ vt)
        ok = np.sqrt(((xs - ys) ** 2).sum(axis=2).mean(axis=1)) <= self.rmsd
        # A flipped OH is diluted in the RMSD of a large molecule, so test each X-H direction.
        p, q = (c[:, self._xh[:, 1]] - c[:, self._xh[:, 0]] for c in (xs, ys))
        lengths = np.linalg.norm(p, axis=2) * np.linalg.norm(q, axis=2)
        ok &= ((p * q).sum(axis=2) >= np.cos(np.radians(MAX_XH_TURN)) * lengths).all(axis=1)
        # Likewise an inverted centre (amine N, or stereo left unspecified in the graph).
        hx, hy = self._handedness(x), self._handedness(ys)
        inverted = (hx * hy < 0) & (np.minimum(abs(hx), abs(hy)) > MIN_PYRAMID)
        return bool((ok & ~inverted.any(axis=1)).any())


class DistanceIndex:
    """Conservative rejection filter. Final assignment still requires Identity.equivalent.

    For aligned n-atom poses, the sum of squared pair-distance changes cannot
    exceed n times the sum of squared positional changes, by reverse triangle
    inequality and the centered pairwise sum-of-squares identity. Apply this
    necessary condition to every allowed mapping before attempting SVD.
    """

    def __init__(self, identity):
        self.identity = identity
        n = len(identity._keep)
        self.threshold = (n * identity.rmsd) ** 2
        self.i, self.j = np.triu_indices(n, 1)
        self.enabled = len(identity._maps) * len(self.i) <= 16384
        self.reference = []

    def add(self, x, index=None):
        if not self.enabled:
            return
        coords = self.identity._coords(x)
        distances = np.linalg.norm(coords[self.i] - coords[self.j], axis=1)
        if index is None:
            self.reference.append(distances)
        else:
            self.reference[index] = distances

    def candidates(self, x, size):
        if not self.enabled or not size:
            return range(size)
        from scipy.spatial.distance import cdist

        coords = self.identity._coords(x)[self.identity._maps]
        probe = np.linalg.norm(coords[:, self.i] - coords[:, self.j], axis=2)
        least = cdist(self.reference, probe, "sqeuclidean").min(axis=1)
        return np.flatnonzero(least <= self.threshold + 1e-9)
