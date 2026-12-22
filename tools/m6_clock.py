"""Exploratory high-rotor test. In-memory search, timed through online deduplication."""

import csv
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from time import perf_counter
from PyConSolv.ensemble import Options
from PyConSolv.ensemble.search import Organic, load_molecule, Identity, proposals

PANEL = dict(
    chain="CCCCCCCCCCCC",
    cyano="N#CCCCCCCCCCO",
    ester="CCOC(=O)CCCCCCCO",
    diamine="NCCCCCCCCCN",
    ether="CCOCCOCCOCCO",
    thio="CSCCCCCCCCO",
)
ARMS = ["energy", "mixture", "flow", "shuffled", "harmonic"]
SEEDS = [4933, 14939, 98327, 6101, 91453]


def trial(job):
    name, policy, seed = job
    if "--native" in sys.argv:
        search.embed = native if policy == "etkdg" else original
    start = perf_counter()
    opt = Options(smiles=PANEL[name], policy=policy, attempts=200, seed=seed)
    mol = load_molecule(opt)
    system = Organic(mol)
    if len(system.q) < 8:
        raise ValueError((name, len(system.q)))
    model_time = 0.0

    def cache(tag, meta, calculate):
        nonlocal model_time
        t = perf_counter()
        row = dict(id=tag, **meta, **calculate())
        if tag.startswith("model-"):
            model_time += perf_counter() - t
        return row

    archive = []
    identity = Identity(mol)
    times = []
    for row in proposals(system, identity, opt, cache):
        elapsed = perf_counter() - start
        times.append(elapsed)
        if "energy" in row:
            archive.append((elapsed, row))

    # Offline scoring excludes output formatting and uses only completed proposals.
    def count(cap):
        found = []
        for t, r in sorted(archive, key=lambda v: v[1]["energy"]):
            if t <= cap and not any(identity.equivalent(r["x"], s["x"]) for s in found):
                found.append(r)
        return [r["energy"] for r in found]

    return dict(
        name=name,
        seed=seed,
        arm=policy,
        rotors=len(system.q),
        seconds=times[-1],
        training=model_time,
        attempts2s=sum(t <= 2 for t in times),
        failures=200 - len(archive),
        timed=count(2.0),
        fixed=count(float("inf")),
    )


if __name__ == "__main__":
    if "--fresh" in sys.argv:
        PANEL = dict(
            alkene="CCC/C=C/CCCCCCCO",
            fluoro="FCCCCCCCCCCO",
            amide="CCCCCC(=O)NCCCCCO",
            ether="COCCCOCCCOCC",
            sulfone="CCCS(=O)(=O)CCCCCCO",
            diene="CC/C=C/CCCC/C=C/CCCO",
        )
        ARMS = ["energy", "etkdg", "flow", "marginal", "resample"]
        SEEDS = [50101, 50111, 50119, 50123, 50129]
    if "--native" in sys.argv:
        # Change only the ETKDG embedding retry setting. Use the same relaxation,
        # structure validator and timer as the energy control.
        ARMS = ["energy", "etkdg"]
        from PyConSolv.ensemble import search
        from rdkit import Chem
        from rdkit.Chem import AllChem

        original = search.embed

        def native(m, seed):
            copy = Chem.Mol(m)
            params = AllChem.ETKDGv3()
            params.numThreads = 1
            params.randomSeed = int(seed)
            return (
                copy.GetConformer().GetPositions()
                if AllChem.EmbedMolecule(copy, params) == 0
                else None
            )

    jobs = [(n, a, s) for s in SEEDS for n in PANEL for a in ARMS]
    np.random.default_rng(7051).shuffle(jobs)
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("fork")) as pool:
        rows = list(pool.map(trial, jobs))
    floor = {n: min(min(r["fixed"]) for r in rows if r["name"] == n) for n in PANEL}
    for r in rows:
        for key in ("timed", "fixed"):
            r[key] = sum(x <= floor[r["name"]] + 3 for x in r[key])
    with Path(sys.argv[1] if len(sys.argv) > 1 else "runs/m6/indexed.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for a in ARMS:
        print(
            a,
            {
                key: round(np.mean([r[key] for r in rows if r["arm"] == a]), 3)
                for key in ("fixed", "timed", "seconds", "training", "attempts2s", "failures")
            },
        )
