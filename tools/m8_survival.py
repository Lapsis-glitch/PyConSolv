"""M8: how many force-field structures survive as new low-energy GFN2 conformers, before and after?

The earlier route is the package at commit 4639b44: MMFF94 search with the default policy, then a
very tight GFN2 optimization of the lowest representatives. That version lists a conformer and its
mirror image separately by default, which wastes half of the optimizations on many molecules. The
fair comparison is therefore its --merge-mirrors option. The default is run as well.

A structure survives if it ends as a minimum within WINDOW kcal/mol of the lowest one known and no
earlier structure of the same route has found that minimum. Mirror images count once. The new search
is evaluated at the same cost: GFN2 evaluations plus one for each force-field optimization.

usage: m8_survival.py run WORKERS SEED SOLVENT NAME...
       m8_survival.py table OUTPUT.csv SEED SOLVENT NAME...     (NAME may be held-out or development)
"""

import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from m8_score import VERIFIED, WINDOW, interval, molecules
from m8_search import ROOT as SEARCH
from PyConSolv.ensemble import Options
from PyConSolv.ensemble.explore import FORCE_FIELD_COST, Archive
from PyConSolv.ensemble.identity import Identity
from PyConSolv.ensemble.search import load_molecule

EARLIER, REPOSITORY = "4639b44", Path(__file__).resolve().parents[1]
ATTEMPTS, PROMOTED = 3000, 300
ARMS = {"merged": ["--merge-mirrors"], "default": []}
OUT = Path(os.environ.get("M8_SURVIVAL_ROOT", "runs/m8/survival")).resolve()


def refinement_calls(folder):
    """Evaluations in xTB optimizations: steps, the first and the last energy."""
    steps = [
        re.findall(r"CONVERGED AFTER\s+(\d+)\s+ITERATIONS", p.read_text(errors="replace"))
        for p in folder.glob("jobs/*/attempt-*/output.log")
    ]
    return sum(int(s[-1]) + 2 if s else 200 for s in steps)


def run(name, smiles, seed, solvent, workers, arm):
    """Run the earlier route and keep its GFN2 results."""
    path = OUT / f"{name}-{seed}-{solvent}-{arm}.json"
    if path.exists():
        return "exists"
    with tempfile.TemporaryDirectory(prefix="m8-survival-") as tmp:
        archive = ["git", "-C", str(REPOSITORY), "archive", EARLIER, "src"]
        source = subprocess.run(archive, capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", tmp], input=source.stdout, check=True)
        folder = Path(tmp) / "run"
        command = [sys.executable, "-m", "PyConSolv.ensemble", "--smiles", smiles]
        command += ["--attempts", str(ATTEMPTS), "--refine", "gfn2", "--limit", str(PROMOTED)]
        command += ["--solvent", solvent, "--seed", str(seed), "--workers", str(workers)]
        command += ["--output", str(folder), *ARMS[arm]]
        env = dict(os.environ, PYTHONPATH=f"{tmp}/src")
        done = subprocess.run(command, capture_output=True, text=True, env=env)
        if done.returncode:
            return "failed: " + done.stderr.strip()[-300:]
        stages = json.loads((folder / "summary.json").read_text())["stages"]
        calls = refinement_calls(folder)
        result = dict(
            name=name,
            command=command,
            representatives=stages[0]["distinct"],
            started=stages[1]["attempts"],
            completed=stages[1]["accepted"],
            calls=calls,
            cost=calls + FORCE_FIELD_COST * ATTEMPTS,
            rows=[
                dict(energy=r["energy"], x=r["x"], members=r["members"])
                for r in json.loads((folder / "gfn2.json").read_text())
            ],
        )
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    return f"{result['started']} optimized, {len(result['rows'])} classes, {calls} calls"


def table(output, seed, solvent, names, known):
    records = []
    for name in names:
        label = f"{name}-{seed}-{solvent}"
        pool = json.loads((VERIFIED / f"{label}.json").read_text())["rows"]
        history = json.loads((SEARCH / label / "summary.json").read_text())["stages"][0]["history"]
        identity = Identity(load_molecule(Options(smiles=known[name])), merge_mirrors=True)
        old, archives = {}, {}
        for arm in ARMS:
            old[arm] = json.loads((OUT / f"{label}-{arm}.json").read_text())
            archives[arm] = Archive(identity)
            for r in old[arm]["rows"]:
                archives[arm].add(r["energy"], np.array(r["x"]))
        floor = min([r["energy"] for r in pool] + [a.floor for a in archives.values()])
        record = dict(name=name)
        for arm, archive in archives.items():
            survived = sum(r["energy"] <= floor + WINDOW for r in archive.rows)
            record.update(
                {
                    f"{arm}_cost": round(old[arm]["cost"]),
                    f"{arm}_started": old[arm]["started"],
                    f"{arm}_survived": survived,
                    f"{arm}_share": round(survived / old[arm]["started"], 4),
                }
            )
        cost = old["merged"]["cost"]
        low = [r for r in pool if r["found_at"] is not None and r["energy"] <= floor + WINDOW]
        survived = sum(r["found_at"] <= cost for r in low)
        started = max([h["optimizations"] for h in history if h["cost"] <= cost], default=0)
        record.update(
            new_started=started,
            new_survived=survived,
            new_share=round(survived / max(1, started), 4),
            # The whole search, where most of the low conformers may already be known
            end_started=history[-1]["optimizations"],
            end_survived=len(low),
            end_share=round(len(low) / max(1, history[-1]["optimizations"]), 4),
        )
        records.append(record)
        print(record, flush=True)
    with open(output, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    share = {k: 100 * np.array([r[f"{k}_share"] for r in records]) for k in (*ARMS, "new", "end")}
    print("surviving structures: " + ", ".join(f"{k} {v.mean():.1f}%" for k, v in share.items()))
    print("new - merged %+.1f [%+.1f, %+.1f] points" % interval(share["new"] - share["merged"]))
    found = [np.array([max(r[f"{k}_survived"], 0.5) for r in records]) for k in ("new", "merged")]
    ratio = np.exp(interval(np.log(found[0] / found[1])))
    print("conformers at equal cost, new/merged %.2f [%.2f, %.2f]" % tuple(ratio))


if __name__ == "__main__":
    mode, first, seed, solvent = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    small, development, held_out = molecules()
    known = {**small, **development, **held_out}
    groups = {"small": small, "development": development, "held-out": held_out}
    names = [n for name in sys.argv[5:] for n in groups.get(name, [name])]
    if mode == "run":
        for name in names:
            for arm in ARMS:
                status = run(name, known[name], seed, solvent, int(first), arm)
                print(name, arm, status, flush=True)
    else:
        table(first, seed, solvent, names, known)
