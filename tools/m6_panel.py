"""Frozen small external challenge. Run with the xTB module loaded."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import m4_compare as bench
from m4_score import report
from PyConSolv.ensemble import run, Options
from PyConSolv.ensemble.backends import digest

PANEL = dict(
    ester="CCOC(=O)CCCO",
    diamine="NCCCCCN",
    sulfone="CS(=O)(=O)CCCO",
    ether="OCCOCCOCCO",
    phenoxy="OCCCOc1ccccc1",
    nitrile="N#CCCCCCCO",
)
SEEDS = [59083, 97687]
POLICIES = ["energy", "adaptive", "mixture", "shuffled", "flow", "combined"]
ARMS = ["standard", "openconf", "rdkit"] + POLICIES
ROOT = Path("runs/m6").resolve()
bench.PANEL = PANEL
bench.ROOT = ROOT


def trial(job):
    name, seed, arm = job
    path = ROOT / "scored" / f"{name}-{seed}-{arm}.json"
    if path.exists():
        return
    if arm not in POLICIES:
        return bench.trial(job)
    policy = {"adaptive": "energy", "combined": "flow"}.get(arm, arm)
    opts = Options(
        smiles=PANEL[name],
        seed=seed,
        attempts=100,
        policy=policy,
        refine="gfn2",
        limit=10,
        diversity=0,
        frequencies=True,
        adaptive=arm in ("adaptive", "combined"),
    )
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        start = time.perf_counter()
        try:
            run(d, opts)
        except RuntimeError as err:
            if "No valid gfn2 conformer" not in str(err):
                raise
        total = time.perf_counter() - start

        def read(p):
            return json.loads(p.read_text())

        def records(prefix):
            return [read(p) for p in sorted((d / "records").glob(prefix + "-*.json"))]

        rows = records("gfn2")
        gen = total - sum(r["seconds"] for r in rows)
        for r in rows:
            r["id"] = path.stem + "-" + r["id"]
        mmff = read(d / "mmff.json")
        train = sum(r["seconds"] for r in records("model"))
        proposals = records("mmff")
        drawn = {r["id"] for r in proposals if r["proposal"] in ("flow", "mixture", "shuffled")}
        result = dict(
            name=name,
            seed=seed,
            arm=arm,
            generated=len(mmff),
            gen=gen,
            total=total,
            rows=rows,
            train=train,
            drawn=len(drawn),
            exclusive=sum(set(g["members"]) <= drawn for g in mmff),
            failures=sum("error" in r for r in proposals),
            archive=mmff,
        )
        path.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
        path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    if sys.argv[1:] == ["score"]:
        report(ROOT / "scored", PANEL, SEEDS, ARMS, "docs/m6-results.csv")
    else:
        if (
            digest(shutil.which("xtb"))
            == "5d6740994e7cbf726d565e6cac7eae8b9e23350dc4ce1c6dd302c56a8337b819"
        ):
            raise RuntimeError("Bad xTB executable, load the module")
        (ROOT / "scored").mkdir(exist_ok=True, parents=True)
        jobs = [(n, s, a) for s in SEEDS for n in PANEL for a in sys.argv[1:]]
        with ProcessPoolExecutor(min(12, len(jobs))) as pool:
            for i, _ in enumerate(pool.map(trial, jobs)):
                print(i + 1, flush=True)
