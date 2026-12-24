"""M8: verify the complete ensembles of CREST and PyConSolv in the same way and compare them.

1. Every conformer of both programs is optimized again with GFN2 (xTB, very tight). Structures that
   CREST lists more than WINDOW + MARGIN above its lowest valid one are left out. On the development
   molecules this optimization lowered the energy by more than 1 kcal/mol in 3 of 4156 cases.
2. The results are pooled and grouped with the identity rule, starting from the lowest energy. Mirror
   images count once. A program has found a class if one of its structures is equivalent to the class.
   Structures that CREST filed as rotamers count as found by CREST.
3. The classes up to WINDOW kcal/mol above the lowest true minimum form three strata: found by CREST
   only, by PyConSolv only, by both. A Hessian for a random sample of each stratum gives the share of
   true minima, which corrects the size of the stratum.
4. The CPU time of a search is its share of the evaluations of CREST times RELATIVE_CPU, the CPU time
   per evaluation relative to CREST from m8_cpu.py. Raw CPU times depend on what else was running.

usage: m8_score.py verify WORKERS SEED SOLVENT NAME...
       m8_score.py table OUTPUT.csv SEED SOLVENT NAME...     (NAME may be held-out or development)
"""

import csv
import gzip
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

from m8_crest import ROOT as CREST, read_ensemble
from m8_panel import SMALL, flexible
from m8_search import FIRST, ROOT, SECOND, check_programs, crest_calls, crest_run
from PyConSolv.ensemble import Options, backends, identity, workflow
from PyConSolv.ensemble.explore import Archive
from PyConSolv.ensemble.search import Organic, load_molecule

VERIFIED = Path(os.environ.get("M8_VERIFIED_ROOT", "runs/m8/verified")).resolve()
WINDOW, WINDOWS, SAMPLE, KT = 3.0, (1.0, 2.0, 3.0), 40, 0.592484
MARGIN = 1.0
FRACTIONS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)
SECOND_TEST = 0.25  # share of the evaluations of CREST for the second test
GOAL = 1.1
TIMEOUT = 1800
# Ratios of a molecule for which PyConSolv failed from both seeds, and the largest that counts
FAILED, HIGHEST = 0.5, 2.0
RELATIVE_CPU = 1.60  # the largest of three development molecules, see the protocol


def molecules():
    development, held_out = flexible()
    return SMALL, development, held_out


def optimize(job):
    """Very tight GFN2 minimum as (energy, geometry), or the reason why there is none."""
    smiles, solvent, x, frequencies = job
    options = Options(smiles=smiles, refine="gfn2", solvent=solvent, frequencies=frequencies)
    system = Organic(load_molecule(options))
    info = backends.describe("gfn2", options, system.elements)
    for _ in range(2):
        with tempfile.TemporaryDirectory(prefix="m8-score-") as tmp:
            try:
                result = backends.optimize(Path(tmp), info, system.elements, np.array(x), TIMEOUT)
            except backends.SaddlePoint as saddle:
                return dict(saddle=saddle.lowest, x=saddle.x.tolist(), mode=saddle.mode.tolist())
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired):
                continue
        if system.validated(result["x"]):
            return "changed"
        return result["energy"], np.asarray(result["x"]).tolist()
    return "crashed"


def holds_minimum(job):
    """Does a class contain a true minimum? None if the Hessian failed twice.

    A structure with a nonpositive mode is moved along that mode in both directions. The class
    counts if one of the two optimizations ends in it.
    """
    smiles, solvent, x = job
    result = optimize((smiles, solvent, x, True))
    if result in ("changed", "crashed"):
        return None if result == "crashed" else False
    same = identity.Identity(load_molecule(Options(smiles=smiles)), merge_mirrors=True).equivalent
    if not isinstance(result, dict):
        return bool(same(np.array(x), np.array(result[1])))
    saddle, mode = np.array(result["x"]), np.array(result["mode"])
    step = 0.4 * mode / np.linalg.norm(mode, axis=1).max()
    for side in (1, -1):
        end = optimize((smiles, solvent, (saddle + side * step).tolist(), True))
        if isinstance(end, tuple) and same(np.array(x), np.array(end[1])):
            return True
    return False


def heavy_identity(mol):
    """The identity rule without the hydrogens on O, N and S."""
    polar, identity.POLAR = identity.POLAR, set()
    try:
        return identity.Identity(mol, merge_mirrors=True)
    finally:
        identity.POLAR = polar


def pooled(rule, structures, tolerance=Archive.TOLERANCE):
    """Group (energy, geometry, source) structures. Sources are "crest", "rotamer" or a cost."""
    archive = Archive(rule)
    archive.TOLERANCE = tolerance
    for energy, x, _ in sorted(structures, key=lambda s: s[0]):
        archive.add(energy, np.asarray(x))
    n = len(archive.rows)
    found = [dict(crest=False, rotamer=False, found_at=None) for _ in range(n)]
    for energy, x, source in structures:  # a structure can belong to several classes
        x = np.asarray(x)
        near = np.flatnonzero(np.abs(archive.energies[:n] - energy) < tolerance)
        for j in archive.index.candidates(x, n, near):
            if not rule.equivalent(archive.rows[j]["x"], x):
                continue
            if isinstance(source, str):
                found[j][source] = True
            elif found[j]["found_at"] is None or source < found[j]["found_at"]:
                found[j]["found_at"] = source
    return [
        dict(f, energy=r["energy"], x=np.asarray(r["x"]).tolist())
        for f, r in zip(found, archive.rows)
    ]


def new_rotamers(rotamers, conformers, rule):
    """Structures in crest_rotamers.xyz that match no listed conformer and no earlier one."""
    known, out = Archive(rule), []
    for r in conformers:
        known.add(r["energy"], np.array(r["x"]))
    for r in rotamers:
        if known.add(r["energy"], np.array(r["x"]))[1]:
            out.append(r)
    return out


def abandoned(name, solvent):
    """Whether CREST failed from both seeds."""
    logs = [(CREST / f"{name}-{seed}-{solvent}.log").exists() for seed in (FIRST, SECOND)]
    return crest_run(name, solvent) is None and all(logs)


def verify(name, smiles, seed, solvent, pool):
    path = VERIFIED / f"{name}-{seed}-{solvent}.json"
    if path.exists():
        return "exists"
    stem = crest_run(name, solvent)
    if stem is None:
        return "CREST failed twice" if abandoned(name, solvent) else "waits for CREST"
    folder = ROOT / f"{name}-{seed}-{solvent}"
    if not (folder / "cost.json").exists():
        return "waits for PyConSolv"
    cost = json.loads((folder / "cost.json").read_text())
    ours = []
    if "failed" not in cost:
        code = json.loads((folder / "manifest.json").read_text())["code"]
        if code != workflow._fingerprint(Options(smiles=smiles), [])["code"]:
            raise RuntimeError(f"{folder} comes from another version of the search")
        ours = json.loads((folder / "search.json").read_text())
    mol = load_molecule(Options(smiles=smiles))
    system, rule = Organic(mol), identity.Identity(mol, merge_mirrors=True)
    crest = json.loads(stem.with_suffix(".json").read_text())
    log = stem.with_suffix(".log").read_text(errors="replace")
    listed = crest["rows"]
    with tempfile.TemporaryDirectory() as tmp:
        plain = Path(tmp) / "rotamers.xyz"
        plain.write_bytes(gzip.decompress(Path(f"{stem}-rotamers.xyz.gz").read_bytes()))
        rotamers = read_ensemble(plain, [a.GetSymbol() for a in mol.GetAtoms()])
    valid = [r["energy"] for r in listed if not system.validated(np.array(r["x"]))]
    limit = min(valid) + WINDOW + MARGIN
    listed, rotamers = ([r for r in rows if r["energy"] <= limit] for rows in (listed, rotamers))
    extra = new_rotamers(rotamers, listed, rule)

    starts = [r["x"] for r in listed + extra + ours]
    tight = list(pool.map(optimize, [(smiles, solvent, x, False) for x in starts], chunksize=4))
    source = ["crest"] * len(listed) + ["rotamer"] * len(extra) + [r["found_at"] for r in ours]
    good = [(*t, s) for t, s in zip(tight, source) if isinstance(t, tuple)]
    rows, removed = pooled(rule, good), 0
    while holds_minimum((smiles, solvent, rows[0]["x"])) is False:  # the window needs a true minimum
        rows, removed = rows[1:], removed + 1
    for r in rows:
        r["degeneracy"] = rule.degeneracy(np.array(r["x"]))
    floor, rng, shares = rows[0]["energy"], np.random.default_rng(5), {}
    for label, ids in strata([r for r in rows if r["energy"] <= floor + WINDOW]).items():
        chosen = [ids[i] for i in rng.permutation(len(ids))[:SAMPLE]]
        checks = list(pool.map(holds_minimum, [(smiles, solvent, r["x"]) for r in chosen]))
        shares[label] = dict(
            sampled=sum(c is not None for c in checks),
            minima=sum(c is True for c in checks),
            crashed=checks.count(None),
        )
    # The same without regard to the directions of O-H, N-H and S-H bonds, and without Hessians
    low = [g for g in good if floor <= g[0] <= floor + WINDOW]
    heavy = strata(pooled(heavy_identity(mol), low, tolerance=99.0))
    failed = {
        reason: dict(
            crest=sum(t == reason and isinstance(s, str) for t, s in zip(tight, source)),
            pyconsolv=sum(t == reason and not isinstance(s, str) for t, s in zip(tight, source)),
        )
        for reason in ("changed", "crashed")
    }
    result = dict(
        name=name,
        smiles=smiles,
        solvent=solvent,
        seed=seed,
        rows=rows,
        shares=shares,
        removed_below_the_lowest_minimum=removed,
        heavy={k: len(v) for k, v in heavy.items()},
        flips=len(system.flips),  # amide-type bonds, which CREST does not turn
        failed=failed,
        crest=dict(
            seed=crest["seed"],
            program=crest["command"][0],
            calls=crest_calls(name, solvent),
            restarts=log.count("N E W   I T E R A T I O N") - 1,
            cpu=crest["cpu"],
            conformers=len(crest["rows"]),
            listed=len(listed),
            filed=len(extra),
        ),
        pyconsolv=cost,
        structures=[(e, np.round(x, 5).tolist(), s) for e, x, s in good],
    )
    VERIFIED.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
    path.with_suffix(".tmp").replace(path)
    return "verified"


def strata(rows):
    """Classes found by CREST only, PyConSolv only and both."""
    out = dict(crest=[], pyconsolv=[], both=[])
    for r in rows:
        theirs, mine = r["crest"] or r["rotamer"], r["found_at"] is not None
        out["both" if theirs and mine else "crest" if theirs else "pyconsolv"].append(r)
    return out


def coverage(d, window=WINDOW, limit=np.inf, weighted=False):
    """Corrected coverage of CREST and of PyConSolv after `limit` evaluations, and the total."""
    floor = min(r["energy"] for r in d["rows"])
    low = [r for r in d["rows"] if r["energy"] <= floor + window]
    size, early = {}, 0.0
    for label, rows in strata(low).items():
        s = d["shares"].get(label, {})
        keep = s["minima"] / s["sampled"] if s.get("sampled") else 1.0
        value = [
            keep * (r["degeneracy"] * np.exp(-(r["energy"] - floor) / KT) if weighted else 1.0)
            for r in rows
        ]
        size[label] = sum(value)
        if label != "crest":
            early += sum(v for v, r in zip(value, rows) if r["found_at"] <= limit)
    total = sum(size.values())
    return (size["crest"] + size["both"]) / total, early / total, total


def interval(values, draws=50000):
    """Mean with the 95% bootstrap interval over molecules."""
    values = np.asarray(values)
    means = np.random.default_rng(8191).choice(values, (draws, len(values))).mean(1)
    return values.mean(), *np.percentile(means, [2.5, 97.5])


def geometric(ratios):
    """Geometric mean with its 95% confidence interval from Student's t distribution."""
    logs = np.log(ratios)
    half = stats.t.ppf(0.975, len(logs) - 1) * logs.std(ddof=1) / np.sqrt(len(logs))
    return np.exp([logs.mean(), logs.mean() - half, logs.mean() + half])


def capped(mine, crest):
    """Ratio of two coverages, between FAILED and HIGHEST."""
    return float(np.clip(mine / max(crest, 1e-9), FAILED, HIGHEST))


def table(output, seed, solvent, names):
    records = []
    failed = [n for n in names if abandoned(n, solvent)]
    names = [n for n in names if n not in failed]
    if failed:
        print("Left out because CREST failed from both seeds:", *failed)
    paths = {n: VERIFIED / f"{n}-{seed}-{solvent}.json" for n in names}
    missing = [n for n in names if not paths[n].exists()]
    if missing:
        raise SystemExit("There are no verified data for " + ", ".join(missing))
    for name in names:
        d = json.loads(paths[name].read_text())
        crest, mine, total = coverage(d)
        cost, theirs, heavy = d["pyconsolv"], d["crest"], d["heavy"]
        found = [heavy["both"] + heavy[k] for k in ("pyconsolv", "crest")]
        early = coverage(d, limit=SECOND_TEST * theirs["calls"])[1]
        # An attempt that failed is charged with its whole budget.
        evaluations = cost["calls"] + cost["budget"] * len(cost["errors"])
        row = dict(name=name, minima=round(total, 1), crest=crest, pyconsolv=mine)
        row["ratio"] = capped(mine, crest)
        row["ratio_heavy_atoms"] = capped(*found)
        row[f"ratio_at_{SECOND_TEST}"] = capped(early, crest)
        for w in WINDOWS[:-1]:
            row[f"crest_{w:.0f}"], row[f"pyconsolv_{w:.0f}"], _ = coverage(d, w)
        row["crest_weighted"], row["pyconsolv_weighted"], _ = coverage(d, weighted=True)
        for f in FRACTIONS:
            row[f"at_{f}"] = coverage(d, limit=f * theirs["calls"])[1]
        row.update(
            crest_calls=theirs["calls"],
            calls=round(evaluations),
            call_share=evaluations / theirs["calls"],
            crest_cpu=round(theirs["cpu"]),
            cpu=round(cost["cpu"]),
            crest_seed=theirs["seed"],
            seed=cost["seed"],
            failures=len(cost["errors"]),
            crest_restarts=theirs["restarts"],
            flips=d["flips"],
            removed_below_the_lowest_minimum=d["removed_below_the_lowest_minimum"],
            **{f"minima_{k}": f"{v['minima']}/{v['sampled']}" for k, v in d["shares"].items()},
            **{f"{k}_{p}": n for k, v in d["failed"].items() for p, n in v.items()},
        )
        records.append(row)
    with open(output, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        for r in records:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    return records


def report(records):
    def column(key, rows=records):
        return np.array([r[key] for r in rows], float)

    def ratio(key, rows=records):
        return "%.4f [%.4f, %.4f]" % tuple(geometric(column(key, rows)))

    print(f"{len(records)} molecules")
    for r in records:
        print(
            f"  {r['name']:8s} {r['minima']:7.0f} minima  CREST {100 * r['crest']:5.1f}%  PyConSolv "
            f"{100 * r['pyconsolv']:5.1f}%  ratio {r['ratio']:.2f}  heavy atoms "
            f"{r['ratio_heavy_atoms']:.2f}  evaluations {100 * r['call_share']:.0f}%"
        )
    print("ratio (geometric mean)     ", ratio("ratio"))
    print("  heavy atoms only         ", ratio("ratio_heavy_atoms"))
    for text, key in (("an amide-type bond", "flips"), ("a restart of CREST", "crest_restarts")):
        group = [r for r in records if r[key] == 0]
        if 1 < len(group) < len(records):
            print(f"  {len(group)} without {text}", ratio("ratio", group))
    print(f"median ratio {np.median(column('ratio')):.3f}, above 1.10: {(column('ratio') >= 1.1).sum()}")
    for label in sorted({r["name"].split("-")[0] for r in records if "-" in r["name"]}):
        group = [r for r in records if r["name"].startswith(label + "-")]
        if len(group) > 1:
            print(f"  {label:4s} {len(group)} molecules        ", ratio("ratio", group))
    print("evaluations, PyConSolv/CREST", ratio("call_share"))
    if RELATIVE_CPU:
        cpu = RELATIVE_CPU * geometric(column("call_share"))[0]
        first = geometric(column("ratio"))[1]
        second = geometric(column(f"ratio_at_{SECOND_TEST}"))[1]
        met = first >= GOAL and cpu < 1
        print(f"CPU time, PyConSolv/CREST   {cpu:.2f} with {RELATIVE_CPU} per evaluation")
        print(f"GOAL {'MET' if met else 'NOT MET'}: lower limit {first:.5f}, needed {GOAL}")
        print(f"after {SECOND_TEST:.0%} of the evaluations of CREST: ratio", ratio(f"ratio_at_{SECOND_TEST}"))
        if met:
            print(f"second test {'MET' if second >= GOAL else 'NOT MET'}: lower limit {second:.5f}")
    for label, a, b in (
        ("3 kcal/mol", "pyconsolv", "crest"),
        ("2 kcal/mol", "pyconsolv_2", "crest_2"),
        ("1 kcal/mol", "pyconsolv_1", "crest_1"),
        ("Boltzmann-weighted", "pyconsolv_weighted", "crest_weighted"),
    ):
        x, y = 100 * column(a), 100 * column(b)
        text = "%+.1f [%+.1f, %+.1f]" % interval(x - y)
        print(f"{label:19s} CREST {y.mean():5.1f}%  PyConSolv {x.mean():5.1f}%  difference {text}")
    curve = "  ".join(f"{f:g}: {100 * column(f'at_{f}').mean():.0f}%" for f in FRACTIONS)
    print("PyConSolv coverage by share of the evaluations of CREST ", curve)


if __name__ == "__main__":
    mode, first, seed, solvent = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    small, development, held_out = molecules()
    known = {**small, **development, **held_out}
    groups = {"small": small, "development": development, "held-out": held_out}
    names = [n for name in sys.argv[5:] for n in groups.get(name, [name])]
    if mode == "verify":
        check_programs()
        with ProcessPoolExecutor(int(first)) as pool:
            for name in names:
                print(name, verify(name, known[name], seed, solvent, pool), flush=True)
    else:
        report(table(first, seed, solvent, names))
