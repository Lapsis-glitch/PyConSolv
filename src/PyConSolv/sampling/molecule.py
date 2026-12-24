"""Explicit-H, atom-major coordinates in angstroms. Energies in kcal/mol."""

from dataclasses import dataclass
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem as MM, rdMolTransforms as tr
from PyConSolv.misc.torsions import rotors

TARGETS = np.array([-1, 1, 3]) * np.pi / 3
STRETCH = 1.35  # longer bonds, relative to the sum of the covalent radii, are broken


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class Result:
    x: np.ndarray
    reason: str = ""
    initial: float | None = None
    energy: float | None = None
    residual: float | None = None
    converged: bool | None = None


class System:
    def __init__(self, mol):
        self.mol = m = Chem.Mol(mol)
        if not m.GetNumAtoms() or any(a.GetTotalNumHs() for a in m.GetAtoms()):
            raise ValueError("explicit hydrogens required")
        self._supported(m)
        self.mass = np.array([a.GetMass() for a in m.GetAtoms()])
        if not np.all(self.mass > 0):
            raise ValueError("invalid mass")
        self.heavy = np.array([a.GetAtomicNum() > 1 for a in m.GetAtoms()])
        self.stereo = {
            a.GetIdx(): a.GetChiralTag() for a in m.GetAtoms() if a.GetChiralTag()
        }
        self.q = self._rotors(m)
        self.map = tuple(
            (
                a.GetIdx(),
                a.GetAtomicNum(),
                a.GetFormalCharge(),
                int(a.GetChiralTag()),
                a.GetAtomMapNum(),
            )
            for a in m.GetAtoms()
        )
        self.bonds = tuple(
            (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondTypeAsDouble())
            for b in m.GetBonds()
        )
        self.i, self.j = np.triu_indices(len(self.mass), 1)
        self.bond = Chem.GetAdjacencyMatrix(m)[self.i, self.j].astype(bool)
        radii = np.array(
            [
                Chem.GetPeriodicTable().GetRcovalent(a.GetAtomicNum())
                for a in m.GetAtoms()
            ]
        )
        self.length = radii[self.i] + radii[self.j]
        self.longest = STRETCH * self.length
        m.RemoveAllConformers()
        m.AddConformer(Chem.Conformer(len(self.mass)))

    def _supported(self, mol):
        if not MM.MMFFHasAllMoleculeParams(mol):
            raise ValueError("unsupported MMFF94 chemistry")

    def _rotors(self, mol):
        return [tuple(i - 1 for i in q) for q in rotors(mol)]

    def at(self, x):
        if np.shape(x) != (len(self.mass), 3) or not np.isfinite(x).all():
            raise ValueError("coordinates")
        m = Chem.Mol(self.mol)
        m.GetConformer().SetPositions(np.asarray(x, dtype=float))
        return m

    def check(self, x):
        m = self.at(x)
        d = np.linalg.norm(x[self.i] - x[self.j], axis=1)
        if np.any((d < 0.65 * self.length) & ~self.bond):
            return "clash"
        if np.any(((d < 0.65 * self.length) | (d > self.longest)) & self.bond):
            return "bond"
        if self.stereo:
            Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
            if any(
                m.GetAtomWithIdx(i).GetChiralTag() != s for i, s in self.stereo.items()
            ):
                return "stereo"
        return ""

    def angles(self, x):
        m = self.at(x)
        return np.array([tr.GetDihedralRad(m.GetConformer(), *q) for q in self.q])

    def rotate(self, x, delta):
        """RDKit rotates the connected downstream fragment around j-k."""
        m = self.at(x)
        c = m.GetConformer()
        for q, a in zip(self.q, delta, strict=True):
            tr.SetDihedralRad(c, *q, tr.GetDihedralRad(c, *q) + float(a))
        return c.GetPositions()

    def field(self, m):
        return MM.MMFFGetMoleculeForceField(
            m, MM.MMFFGetMoleculeProperties(m, mmffVariant="MMFF94")
        )

    def evaluate(self, x, gradient=False):
        m = self.at(x)
        f = self.field(m)
        return np.array(f.CalcGrad()).reshape(x.shape) if gradient else f.CalcEnergy()

    def relax(self, x, steps=1000):
        r = Result(x)
        r.reason = self.check(x)
        if r.reason:
            return r
        m = self.at(x)
        f = self.field(m)
        r.initial = f.CalcEnergy()
        if not np.isfinite(r.initial):
            r.reason = "initial_energy"
            return r
        r.converged = f.Minimize(maxIts=steps, forceTol=1e-6, energyTol=1e-10) == 0
        r.x = m.GetConformer().GetPositions()
        # Minimize can leave stale internal distances after a rejected final step.
        f = self.field(m)
        r.energy = f.CalcEnergy()
        r.residual = float(np.max(np.abs(f.CalcGrad())))
        if not np.isfinite([r.energy, r.residual]).all():
            r.reason = "nonfinite"
        elif not r.converged:
            r.reason = "iterations"
        elif r.residual > 1e-3:
            r.reason = "residual"
        else:
            r.reason = self.check(r.x)
        return r


def embed(m, seed, tries=1):
    copy = Chem.Mol(m)
    p = MM.ETKDGv3()
    p.randomSeed = int(seed)
    p.maxIterations = tries
    p.numThreads = 1
    p.pruneRmsThresh = -1
    if MM.EmbedMolecule(copy, p) < 0:
        # The torsion preferences reject every ring with a triple bond.
        p.useExpTorsionAnglePrefs = p.useBasicKnowledge = False
        if MM.EmbedMolecule(copy, p) < 0:
            return None
    return copy.GetConformer().GetPositions()


def reference(s):
    # Deterministic reference construction, independent of trial seeds.
    for seed in range(1, 51):
        x = embed(s.mol, seed)
        if x is None:
            continue
        r = s.relax(s.rotate(x, np.pi - s.angles(x)))
        if not r.reason and np.all(abs(wrap(s.angles(r.x) - np.pi)) < 0.1):
            return r
    raise RuntimeError("no stationary trans reference")


def label(angles):
    distances = np.abs(wrap(angles[:, None] - TARGETS))
    code = "".join("-+t"[i] for i in distances.argmin(axis=1))
    return min(code, code[::-1]), bool(np.any(distances.min(axis=1) > np.deg2rad(55)))


def distances(x, ys):
    """Proper Kabsch RMSDs for linear alkanes, whose only heavy symmetry is reversal."""
    x = x - x.mean(0)
    y = np.asarray(ys)
    y = y - y.mean(1, keepdims=True)

    def fit(a):
        u, _, v = np.linalg.svd(a.T @ y)
        u[:, :, -1] *= np.linalg.det(u @ v)[:, None]
        return np.sqrt(np.mean(np.sum((a @ (u @ v) - y) ** 2, axis=2), axis=1))

    return np.minimum(fit(x), fit(x[::-1]))
