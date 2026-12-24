"""M8: how much of the population in explicit solvent do the ensembles of CREST and PyConSolv contain?

The reference is a tempered simulation (GAFF2, TIP3P) that starts from random embedded structures,
so it depends on neither search. A frame counts as covered if its combination of heavy-atom torsion
wells, with symmetry and mirror images merged, occurs in an ensemble. Both ensembles come from the
verified data of m8_score.py. They are compared up to WINDOW kcal/mol above the lowest minimum, and
as delivered: CREST keeps conformers up to 6 kcal/mol, PyConSolv up to 3.

usage: m8_explicit.py simulate SOLVENT NANOSECONDS OPENMM_PYTHON NAME...
       m8_explicit.py table OUTPUT.csv SEED SOLVENT NAME...     (NAME may be held-out or development)
"""

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from m8_score import VERIFIED, interval, molecules
from PyConSolv.ensemble import Options
from PyConSolv.ensemble.identity import Identity
from PyConSolv.ensemble.search import Organic, load_molecule
from PyConSolv.refinement import explicit
from PyConSolv.sampling.molecule import embed

ROOT = Path(os.environ.get("M8_EXPLICIT_ROOT", "runs/m8/explicit")).resolve()
SEED, WINDOW = 59083, 3.0


def setup(smiles):
    mol = load_molecule(Options(smiles=smiles))
    return Organic(mol), Identity(mol, merge_mirrors=True)


def simulate(name, smiles, solvent, nanoseconds, python):
    system, _ = setup(smiles)
    seed, starts = 1, []
    while len(starts) < explicit.LEVELS:
        x = embed(system.mol, seed, tries=20)
        x = None if x is None else system.tidy(x)
        if x is not None and not system.validated(x):
            starts.append(x)
        seed += 1
    clock = time.perf_counter()
    options = dict(solvent=solvent, nanoseconds=nanoseconds, seed=SEED, python=python)
    explicit.simulate(ROOT / f"{name}-{solvent}", system, starts, **options)
    print(f"{name} in {solvent}: {time.perf_counter() - clock:.0f} s", flush=True)


def shares(name, smiles, seed, solvent):
    """Covered population by block, and properties of the reference."""
    system, identity = setup(smiles)
    x, mixing = explicit.load(ROOT / f"{name}-{solvent}")
    rows = json.loads((VERIFIED / f"{name}-{seed}-{solvent}.json").read_text())["rows"]
    known = [dict(id=i, energy=r["energy"], x=np.array(r["x"])) for i, r in enumerate(rows)]
    result = explicit.analyse(system, identity, x, known)
    floor = min(r["energy"] for r in rows)
    low = {i for i, r in enumerate(rows) if r["energy"] <= floor + WINDOW}
    crest = {i for i, r in enumerate(rows) if r["crest"] or r["rotamer"]}
    mine = {i for i, r in enumerate(rows) if r["found_at"] is not None}
    share = np.array([s["blocks"] for s in result["states"]])
    inside = [set(s["conformers"]) for s in result["states"]]
    out = {}
    for method, members in (
        ("crest", crest & low),
        ("pyconsolv", mine & low),
        ("either", low),
        ("crest_delivered", crest),
        ("pyconsolv_delivered", mine),
    ):
        out[method] = share[[bool(i & members) for i in inside]].sum(axis=0)
    unseen = set(result["unseen"])
    out.update(
        states=len(result["states"]),
        above_1_percent=sum(s["population"] >= 0.01 for s in result["states"]),
        # Share of the conformers in the window whose place occurs in solution at all
        crest_occurring=round(1 - len(crest & low & unseen) / max(1, len(crest & low)), 4),
        pyconsolv_occurring=round(1 - len(mine & low & unseen) / max(1, len(mine & low)), 4),
        group_difference=round(result["largest_group_difference"], 4),
        group_distance=round(result["group_distance"], 4),
        **{k: mixing[k] for k in ("nanoseconds", "round_trips", "closest_copies")},
    )
    return out


def table(output, seed, solvent, names, known):
    records = []
    for name in names:
        s = shares(name, known[name], seed, solvent)
        difference = s["pyconsolv"] - s["crest"]
        s = {k: round(v.mean(), 4) if isinstance(v, np.ndarray) else v for k, v in s.items()}
        error = difference.std(ddof=1) / np.sqrt(len(difference))
        records.append(
            dict(name=name, difference=round(difference.mean(), 4), error=round(error, 4), **s)
        )
        print(records[-1], flush=True)
    with open(output, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    column = {k: 100 * np.array([r[k] for r in records], float) for k in records[0] if k != "name"}
    for label, tail in ((f"up to {WINDOW:g} kcal/mol", ""), ("as delivered", "_delivered")):
        a, b = column["pyconsolv" + tail], column["crest" + tail]
        print(f"{label}: population covered by CREST {b.mean():.1f}%, by PyConSolv {a.mean():.1f}%, ", end="")
        print("difference %+.1f [%+.1f, %+.1f] points" % interval(a - b))
    print(f"both ensembles together up to {WINDOW:g} kcal/mol: {column['either'].mean():.1f}%")


if __name__ == "__main__":
    small, development, held_out = molecules()
    known = {**small, **development, **held_out}
    groups = {"small": small, "development": development, "held-out": held_out}
    names = [n for name in sys.argv[5:] for n in groups.get(name, [name])]
    if sys.argv[1] == "simulate":
        for name in names:
            simulate(name, known[name], sys.argv[2], float(sys.argv[3]), sys.argv[4])
    else:
        table(sys.argv[2], int(sys.argv[3]), sys.argv[4], names, known)
