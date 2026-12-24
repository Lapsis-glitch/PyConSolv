"""M8: run the PyConSolv search with a budget tied to the cost of CREST for the same molecule.

The search gets FRACTION of the energy and gradient evaluations that CREST reported. A force-field
clean-up counts as one evaluation, because it takes about as long. This runs the public command on
local scratch space and keeps its JSON files in runs/m8/search. A run that fails is repeated from the
seed SECOND. The evaluations of a failed attempt are not known, so it counts with its whole budget.

usage: m8_search.py small|development|held-out SEED SOLVENT FRACTION JOBS WORKERS [NAME...]
"""

import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from m8_crest import ROOT as CREST
from m8_panel import SMALL, flexible
from PyConSolv.ensemble import Options, backends
from PyConSolv.ensemble.surface import engine

FIRST, SECOND = 59083, 59084
ENGINE = "tblite 0.8.0"
XTB = "debf27a9e0fa4bfb5ca75aafe4b90d8211f08ec2f4a482f375a4987212eaa12a"  # version 6.7.1
ROOT = Path(os.environ.get("M8_SEARCH_ROOT", "runs/m8/search")).resolve()


def check_programs():
    """Refuse to work with other programs than those of the protocol."""
    xtb = backends.describe("gfn2", Options(smiles="CC", refine="gfn2"), ["C", "H"])["sha256"]
    if (engine("gfn2"), xtb) != (ENGINE, XTB):
        raise RuntimeError(f"Found {engine('gfn2')} and the xTB executable {xtb}")


def crest_run(name, solvent):
    """Path without suffix of the finished CREST run, from the second seed if the first failed."""
    for seed in (FIRST, SECOND):
        stem = CREST / f"{name}-{seed}-{solvent}"
        if stem.with_suffix(".json").exists():
            return stem
    return None


def crest_calls(name, solvent):
    """Energy and gradient evaluations that CREST counted. Large numbers look like 1.2687E+05."""
    log = crest_run(name, solvent).with_suffix(".log").read_text(errors="replace")
    return round(float(re.findall(r"Total number of energy\+grad calls:\s+(\S+)", log)[-1]))


def trial(job):
    name, smiles, seed, solvent, budget, workers = job
    out = ROOT / f"{name}-{seed}-{solvent}"
    if (out / "cost.json").exists():
        return out.name, "exists"
    errors, cpu, start = [], 0.0, time.perf_counter()
    for used in (seed, SECOND):
        with tempfile.TemporaryDirectory(prefix="m8-search-") as tmp:
            folder = Path(tmp) / "run"
            command = [sys.executable, "-m", "PyConSolv.ensemble", "--smiles", smiles]
            command += ["--refine", "gfn2", "--solvent", solvent, "--explore", str(budget)]
            command += ["--seed", str(used), "--workers", str(workers), "--output", str(folder)]
            before = resource.getrusage(resource.RUSAGE_CHILDREN)
            done = subprocess.run(command, capture_output=True, text=True)
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            cpu += after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
            if done.returncode:
                errors.append(done.stderr.strip()[-1000:])
                continue
            history = json.loads((folder / "summary.json").read_text())["stages"][0]["history"]
            cost = dict(
                seed=used,
                budget=budget,
                calls=history[-1]["cost"],
                cpu=cpu,
                wall=time.perf_counter() - start,
                errors=errors,
                command=command,
            )
            out.mkdir(parents=True, exist_ok=True)
            for file in ("search", "summary", "manifest", "molecule"):
                shutil.copy(folder / f"{file}.json", out)
        (out / "cost.json").write_text(json.dumps(cost, indent=1))
        return out.name, f"{cost['calls']:.0f} calls, {cpu:.0f} s CPU"
    out.mkdir(parents=True, exist_ok=True)
    cost = dict(failed=True, seed=None, budget=budget, calls=0, cpu=cpu, errors=errors)
    (out / "cost.json").write_text(json.dumps(cost, indent=1))
    return out.name, "failed twice: " + errors[-1][-300:]


if __name__ == "__main__":
    panel, seed, solvent, fraction = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4])
    parallel, workers, names = int(sys.argv[5]), int(sys.argv[6]), sys.argv[7:]
    check_programs()
    molecules = SMALL if panel == "small" else flexible()[panel == "held-out"]
    jobs = []
    for name in names or molecules:
        if crest_run(name, solvent) is None:
            print(name, "has no finished CREST run")
        else:
            budget = round(fraction * crest_calls(name, solvent))
            jobs.append((name, molecules[name], seed, solvent, budget, workers))
    with ProcessPoolExecutor(parallel) as pool:
        for label, status in pool.map(trial, jobs):
            print(label, status, flush=True)
