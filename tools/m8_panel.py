"""M8 molecules. Flexible molecules are chosen by rule, before any search is run on them.

Source: the first 5000 NCI structures that ship with RDKit (Data/NCI/first_5K.smi).
Rule:   neutral, one component, accepted by the conformer search, 8-16 heavy atoms, no molecule from
        an earlier panel. The number of sampled torsions (heavy-atom rotors, OH, SH and amine NH2)
        defines three strata. A fixed shuffle orders each stratum. The first two molecules are for
        development and the following ones are held out.

The rule depends on what the search accepts, which changed during M8. The panel is therefore pinned
in docs/m8-panel.csv, written with the package code of commit 4639b44, and read from there.
"""

import csv
import hashlib
import os
import random
from pathlib import Path

from rdkit import Chem, RDConfig, RDLogger

from PyConSolv.ensemble import Options
from PyConSolv.ensemble.search import Organic, load_molecule

SOURCE = os.path.join(RDConfig.RDDataDir, "NCI", "first_5K.smi")
STRATA = {"7-8": (7, 8), "9-10": (9, 10), "11-12": (11, 12)}
SHUFFLE = 20261222
PINNED = Path(__file__).resolve().parents[1] / "docs/m8-panel.csv"
# Panels of M4 and M6. Their results have been inspected.
SMALL = dict(
    EG="OCCO",
    ME="COCCO",
    DME="COCCOC",
    BD="OCCCCO",
    amine="NCCCO",
    amide="CC(=O)NCCO",
    phenethyl="OCCc1ccccc1",
    ring="OC1CCCCC1",
    ester="CCOC(=O)CCCO",
    diamine="NCCCCCN",
    sulfone="CS(=O)(=O)CCCO",
    ether="OCCOCCOCCO",
    phenoxy="OCCCOc1ccccc1",
    nitrile="N#CCCCCCCO",
)


def torsions(mol):
    """Sampled torsions, counting each amine NH2 group that the current rotor list leaves out."""
    s = Organic(mol)
    have = {frozenset(q[1:3]) for q in s.q}
    extra = 0
    for a in mol.GetAtoms():
        heavy = [b for b in a.GetNeighbors() if b.GetAtomicNum() > 1]
        if a.GetAtomicNum() != 7 or len(heavy) != 1 or a.GetDegree() != 3:
            continue
        if any(b.GetIsConjugated() for b in a.GetBonds()) or heavy[0].GetDegree() < 2:
            continue
        if any(b.GetAtomicNum() > 1 and b.GetIdx() != a.GetIdx() for b in heavy[0].GetNeighbors()):
            extra += frozenset((a.GetIdx(), heavy[0].GetIdx())) not in have
    return len(s.q) + extra


def candidates():
    RDLogger.DisableLog("rdApp.*")
    known = {Chem.CanonSmiles(s) for s in SMALL.values()}
    found = {}
    with open(SOURCE) as stream:
        lines = stream.read().splitlines()
    for line in lines:
        smiles = line.split()[0]
        mol = Chem.MolFromSmiles(smiles) if "." not in smiles else None
        if mol is None or not 8 <= mol.GetNumHeavyAtoms() <= 16:
            continue
        smiles = Chem.MolToSmiles(mol)
        if smiles in known or any(a.GetFormalCharge() for a in mol.GetAtoms()):
            continue
        try:
            found[smiles] = torsions(load_molecule(Options(smiles=smiles)))
        except (ValueError, RuntimeError):
            continue
    return found


def flexible():
    """The pinned development and held-out molecules, two dicts of name -> SMILES."""
    with PINNED.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return tuple({r["name"]: r["smiles"] for r in rows if r["set"] == s} for s in ("development", "held-out"))


def select(development=2, held_out=8):
    """Apply the rule. Reproduces the pinned panel only with the package code of commit 4639b44."""
    found, dev, test = candidates(), {}, {}
    for label, (low, high) in STRATA.items():
        members = sorted(s for s, n in found.items() if low <= n <= high)
        random.Random(SHUFFLE).shuffle(members)
        if len(members) < development + held_out:
            raise RuntimeError(f"Too few molecules in stratum {label}")
        for i, smiles in enumerate(members[: development + held_out]):
            (dev if i < development else test)[f"F{label.split('-')[0]}-{i}"] = smiles
    return dev, test


if __name__ == "__main__":
    with open(SOURCE, "rb") as stream:
        print("source sha256", hashlib.sha256(stream.read()).hexdigest())
    found = candidates()
    for label, (low, high) in STRATA.items():
        print(label, sum(low <= n <= high for n in found.values()), "candidates")
    dev, test = flexible()
    print("rule reproduces the pinned panel:", select() == (dev, test))
    print("development", dev)
    print("held out: ", len(test), "molecules, not printed here on purpose")
