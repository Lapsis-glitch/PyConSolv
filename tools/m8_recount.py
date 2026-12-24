"""M8: count the conformers within 3 kcal/mol with the rules of CREST instead of our own.

This check was added after the results were known. CREST 3.1.0 sorts the structures of each program and
both together with its default thresholds, once with -sort (its default rule, which allows for equivalent
atoms and mirror images) and once with the older -cregen. The structures are those that m8_score.py
optimized. Those of CREST are not merged beforehand, so any that a rule takes for different count twice.

usage: m8_recount.py JOBS OUTPUT.csv SEED SOLVENT NAME...     (NAME may be held-out or development)
"""

import csv
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from m8_crest import CREST
from m8_score import HIGHEST, FAILED, VERIFIED, WINDOW, geometric, molecules
from PyConSolv.ensemble import Options, backends
from PyConSolv.ensemble.search import load_molecule

RULES = ("sort", "cregen")
PROGRAMS = ("crest", "pyconsolv", "both")


def write(path, symbols, structures):
    with open(path, "w") as stream:
        for energy, x, _ in structures:
            stream.write(f"{len(symbols)}\n  {energy / backends.HARTREE:.10f}\n")
            for symbol, (a, b, c) in zip(symbols, x):
                stream.write(f"{symbol:2s} {a:15.8f} {b:15.8f} {c:15.8f}\n")


def count(job):
    """Number of conformers that CREST counts in the structures of one program or of both."""
    label, rule, program = job
    data = json.loads((VERIFIED / f"{label}.json").read_text())
    mol = load_molecule(Options(smiles=data["smiles"]))
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    limit = min(r["energy"] for r in data["rows"]) + WINDOW
    # The source of a structure is "crest", "rotamer" or the evaluation at which PyConSolv found it
    picked = [
        s
        for s in data["structures"]
        if s[0] <= limit and (program == "both" or isinstance(s[2], str) == (program == "crest"))
    ]
    picked.sort(key=lambda s: s[0])
    with tempfile.TemporaryDirectory(prefix="m8-recount-") as tmp:
        write(Path(tmp) / "all.xyz", symbols, picked)
        write(Path(tmp) / "first.xyz", symbols, picked[:1])
        command = [str(CREST), "first.xyz", f"-{rule}", "all.xyz"]
        command += ["-ewin", "10", "-notopo", "-T", "1"]
        env = dict(os.environ, OMP_NUM_THREADS="1")
        subprocess.run(command, cwd=tmp, env=env, capture_output=True, check=True)
        lines = (Path(tmp) / "crest_ensemble.xyz").read_text().splitlines()
    return len(lines) // (len(symbols) + 2)


def main(jobs, output, seed, solvent, names):
    tasks = [(f"{n}-{seed}-{solvent}", r, p) for n in names for r in RULES for p in PROGRAMS]
    with ProcessPoolExecutor(jobs) as pool:
        counts = np.reshape(list(pool.map(count, tasks)), (len(names), len(RULES), len(PROGRAMS)))
    with open(output, "w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["name", *(f"{r}_{p}" for r in RULES for p in PROGRAMS)])
        writer.writerows([n, *row.ravel()] for n, row in zip(names, counts))
    for rule, (crest, mine, both) in zip(RULES, counts.transpose(1, 2, 0)):
        ratio = np.clip(mine / crest, FAILED, HIGHEST)
        print(f"-{rule}: PyConSolv/CREST %.3f [%.3f, %.3f]" % tuple(geometric(ratio)), end=", ")
        share = 100 * np.mean(crest / both), 100 * np.mean(mine / both)
        print("share of all: CREST %.1f%%, PyConSolv %.1f%%" % share)


if __name__ == "__main__":
    small, development, held_out = molecules()
    groups = {"small": small, "development": development, "held-out": held_out}
    seed, solvent = sys.argv[3], sys.argv[4]
    names = [n for name in sys.argv[5:] for n in groups.get(name, [name])]
    missing = [n for n in names if not (VERIFIED / f"{n}-{seed}-{solvent}.json").exists()]
    if missing:
        print("No data for", *missing)
    names = [n for n in names if n not in missing]
    main(int(sys.argv[1]), sys.argv[2], seed, solvent, names)
