"""Reproducible organic conformer proposals and within-level clustering."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from PyConSolv.sampling.molecule import System, TARGETS, wrap, embed
from .identity import Identity, DistanceIndex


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
        raise ValueError("This search supports organic molecules only")
    # No reliable axial stereochemistry perception or inversion test in this workflow.
    if any(mol.HasSubstructMatch(Chem.MolFromSmarts(q)) for q in ("[a]-!@[a]", "[*]=[C]=[*]")):
        raise ValueError("Biaryl axes and cumulated double bonds require separate stereo handling")
    if options.merge_mirrors and (mol.GetRingInfo().NumRings() or Chem.FindPotentialStereo(mol)):
        raise ValueError("Mirror merging requires an acyclic molecule without potential stereo")
    for item in Chem.FindPotentialStereo(mol):
        if item.specified != Chem.StereoSpecified.Specified:
            raise ValueError("Specify all potential stereocentres and E/Z bonds before searching")
    Identity._validate(mol)
    return mol


class Organic(System):
    """Add terminal OH/SH rotors and verify optimized stereochemistry."""

    def __init__(self, mol):
        super().__init__(mol)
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
            refs = [
                b for b in c.GetNeighbors() if b.GetIdx() != a.GetIdx() and b.GetAtomicNum() > 1
            ]
            if refs and not a.GetIsAromatic():
                self.q.append((refs[0].GetIdx(), c.GetIdx(), a.GetIdx(), h.GetIdx()))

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
        if np.any((d < 1.15 * self.length) & ~self.bond):
            return "new_bond"
        return ""


def grouped(records, identity):
    """Lowest-energy representative and all member IDs under deterministic greedy assignment."""
    groups = []
    index = DistanceIndex(identity)
    for r in sorted((r for r in records if "energy" in r), key=lambda r: (r["energy"], r["id"])):
        for j in index.candidates(r["x"], len(groups)):
            rep = groups[j]
            if identity.equivalent(rep["x"], r["x"]):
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
        fraction = 0.3 if system.mol.GetRingInfo().NumRings() else 0.0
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
            x = embed(system.mol, int(rng.integers(1, 2**31 - 1)))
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
                result = system.relax(np.asarray(x), steps=2000)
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
