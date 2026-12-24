"""M8: which conformers do the frames of the simulations in explicit water lead to?

This analysis was added after the planned results were known. Frames of the normal copies are optimized
with GFN2 and ALPB water, as in the last step of --explicit. An ensemble covers a frame if it contains
its minimum, without regard to the directions of O-H, N-H and S-H bonds. The ensembles are

  crest       CREST, up to WINDOW kcal/mol above the lowest conformer
  crest_all   CREST, all conformers and rotamers that it lists (up to 6 kcal/mol)
  search      the search of PyConSolv (up to 3 kcal/mol)
  final       the same and the minima of the frames, as in the result of --explicit. The frames of each
              of the three groups are compared with those of the two others, which are independent.

usage: m8_quench.py run WORKERS SEED SOLVENT NAME...
       m8_quench.py table OUTPUT.csv SEED SOLVENT NAME...     (NAME may be held-out or development)
"""

import csv
import gzip
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from m8_crest import read_ensemble
from m8_explicit import ROOT as SIMULATIONS, WINDOW, setup
from m8_score import VERIFIED, interval, molecules
from m8_search import ROOT as SEARCH, crest_calls, crest_run
from PyConSolv.ensemble import Options, backends
from PyConSolv.ensemble.surface import engine
from PyConSolv.refinement import explicit, quench

ROOT = Path(os.environ.get("M8_QUENCH_ROOT", "runs/m8/quench")).resolve()
BLOCKS = 5  # of each group


def gathered(rule, rows):
    out = quench.Conformers(rule)
    for r in rows:
        out.add(r["energy"], r["x"])
    return out


def run(name, smiles, seed, solvent, workers):
    path = ROOT / f"{name}-{seed}-{solvent}.npz"
    if path.exists():
        return "exists"
    system, identity = setup(smiles)
    options = Options(smiles=smiles, refine="gfn2", solvent=solvent)
    info = dict(backends.describe("gfn2", options, system.elements), engine=engine("gfn2"))
    rows = json.loads((SEARCH / f"{name}-{seed}-{solvent}" / "search.json").read_text())
    search = gathered(quench.heavy_rule(identity, system.heavy), rows)
    x, _ = explicit.load(SIMULATIONS / f"{name}-{solvent}")
    method = dict(info=info, workers=workers, timeout=600)
    census, block = quench.survey(system, search, x, method, blocks=BLOCKS)
    ROOT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        group=block // BLOCKS,
        label=census.label,
        x=np.array(census.found.x),
        energy=[e for e, _ in census.lowest],
        evaluations=census.evaluations,
        missing=census.missing(),
    )
    return f"{len(block)} frames, {len(census.lowest)} conformers, {census.evaluations} evaluations"


def rotamers(name, solvent, symbols):
    with tempfile.TemporaryDirectory() as tmp:
        plain = Path(tmp) / "rotamers.xyz"
        packed = Path(f"{crest_run(name, solvent)}-rotamers.xyz.gz")
        plain.write_bytes(gzip.decompress(packed.read_bytes()))
        return read_ensemble(plain, symbols)


def coverage(job):
    name, smiles, seed, solvent = job
    system, identity = setup(smiles)
    rule = quench.heavy_rule(identity, system.heavy)
    data = np.load(ROOT / f"{name}-{seed}-{solvent}.npz")
    good = data["label"] >= 0
    label, group = data["label"][good], data["group"][good]

    pool = json.loads((VERIFIED / f"{name}-{seed}-{solvent}.json").read_text())["rows"]
    listed = json.loads(crest_run(name, solvent).with_suffix(".json").read_text())["rows"]
    listed += rotamers(name, solvent, system.elements)
    folder = SEARCH / f"{name}-{seed}-{solvent}"
    floor = min(r["energy"] for r in pool)
    crest = [r for r in pool if r["crest"] or r["rotamer"]]
    covers = {}
    for key, rows in dict(
        crest=[r for r in crest if r["energy"] <= floor + WINDOW],
        crest_all=crest + listed,
        search=json.loads((folder / "search.json").read_text()),
    ).items():
        known = gathered(rule, rows)
        covers[key] = np.array([bool(known.like(x)) for x in data["x"]])
    share = {k: c[label].mean() for k, c in covers.items()}
    final = []
    for g in np.unique(group):
        seen = np.isin(np.arange(len(data["x"])), label[group != g])
        final.append((covers["search"] | seen)[label[group == g]].mean())
    share["final"] = np.mean(final)
    above = data["energy"] - floor
    low = above <= WINDOW
    return dict(
        name=name,
        **{k: round(float(v), 4) for k, v in share.items()},
        missing=round(float(data["missing"]), 4),  # estimate for the final result
        # Share of the conformers up to WINDOW that the frames lead to
        **{f"{k}_low": round(float(covers[k][low].mean()), 4) for k in ("crest", "search")},
        **{f"within_{w}": round(float((above[label] <= w).mean()), 4) for w in (3, 4, 5, 6)},
        conformers=len(above),
        low=int(low.sum()),
        lowest=round(float(above.min()), 3),
        frames=len(good),
        failed=int((~good).sum()),
        evaluations=int(data["evaluations"]),
        search_evaluations=round(json.loads((folder / "cost.json").read_text())["calls"]),
        crest_evaluations=crest_calls(name, solvent),
    )


def table(output, seed, solvent, names, known):
    with ProcessPoolExecutor(8) as pool:
        records = list(pool.map(coverage, [(n, known[n], seed, solvent) for n in names]))
    for r in records:
        print(r, flush=True)
    with open(output, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    column = {k: np.array([r[k] for r in records]) for k in records[0] if k != "name"}
    for k in ("crest", "crest_all", "search", "final"):
        print(f"{k:10s} covers {100 * column[k].mean():.1f}% of the frames, lowest", end=" ")
        print(f"{100 * column[k].min():.0f}%, median {100 * np.median(column[k]):.0f}%")
    pairs = ("search", "crest"), ("search", "crest_all"), ("final", "crest_all"), ("final", "search")
    for a, b in pairs:
        print(f"{a} - {b}: %+.1f [%+.1f, %+.1f] points" % interval(100 * (column[a] - column[b])))
    some = column["low"] > 0
    for k in ("crest", "search"):
        mean = 100 * column[f"{k}_low"][some].mean()
        print(f"{k} has {mean:.1f}% of the conformers up to {WINDOW:g} kcal/mol in {some.sum()} molecules")
    for w in (3, 4, 5, 6):
        print(f"{100 * column[f'within_{w}'].mean():.1f}% of the frames lead to minima up to {w} kcal/mol")
    total = (column["search_evaluations"] + column["evaluations"]) / column["crest_evaluations"]
    print("evaluations of search and frames relative to CREST:", end=" ")
    print(f"{np.exp(np.log(total).mean()):.2f} (geometric mean), at most {total.max():.2f}")


if __name__ == "__main__":
    small, development, held_out = molecules()
    known = {**small, **development, **held_out}
    groups = {"small": small, "development": development, "held-out": held_out}
    names = [n for name in sys.argv[5:] for n in groups.get(name, [name])]
    if sys.argv[1] == "run":
        for name in names:
            done = run(name, known[name], int(sys.argv[3]), sys.argv[4], int(sys.argv[2]))
            print(name, done, flush=True)
    else:
        table(sys.argv[2], int(sys.argv[3]), sys.argv[4], names, known)
