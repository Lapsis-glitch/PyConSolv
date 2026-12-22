"""Exploratory full-archive promotion audit on two cases, after locking the pilot."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile
from m6_panel import PANEL, ROOT, Options, bench
from PyConSolv.ensemble import backends


def refine(job):
    name, row = job
    path = ROOT / "full" / f"{name}-{row['id']}.json"
    if path.exists():
        return
    s = bench.Organic(bench.load_molecule(Options(smiles=PANEL[name])))
    info = dict(
        method="gfn2", solvent="gas", frequencies=True, executable=backends.executable("xtb")
    )
    with tempfile.TemporaryDirectory() as tmp:
        try:
            result = backends.optimize(Path(tmp), info, s.elements, row["x"], 180)
            issue = s.validated(result["x"])
            if issue:
                raise ValueError(issue)
        except (RuntimeError, ValueError) as e:
            result = dict(error=str(e))
    path.write_text(json.dumps(dict(id=row["id"], **result)))


if __name__ == "__main__":
    (ROOT / "full").mkdir(exist_ok=True)
    for name in ("ester", "ether"):

        def read(arm):
            return json.loads((ROOT / "scored" / f"{name}-59083-{arm}.json").read_text())

        data = read("energy")

        def archive(arm):
            return [dict(r, seconds=0) for r in read(arm)["archive"]]

        if archive("energy") != archive("adaptive"):
            raise RuntimeError("Archive mismatch")
        with ProcessPoolExecutor(8) as pool:
            list(pool.map(refine, [(name, r) for r in data["archive"]]))
        rows = [json.loads(p.read_text()) for p in (ROOT / "full").glob(name + "-*.json")]
        groups = bench.grouped(
            rows, bench.Identity(bench.load_molecule(Options(smiles=PANEL[name])))
        )
        low = [r for r in groups if r["energy"] <= groups[0]["energy"] + 3]
        print(name, len(rows), sum("error" in r for r in rows), len(low), flush=True)
        for arm in ("energy", "adaptive"):
            ids = {r["parent"] for r in read(arm)["rows"]}
            print(arm, sum(bool(ids.intersection(g["members"])) for g in low), flush=True)
