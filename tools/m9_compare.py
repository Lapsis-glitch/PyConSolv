"""M9: compare CREST and PyConSolv on metal complexes, with the rules of M8.

A panel is a directory with one XYZ file per complex and panel.json from m9_panel.py. Results go to
runs/m9 or to M9_ROOT. Every conformer of both programs is optimized again with GFN2 (xTB, very
tight), the results are pooled and grouped with one identity rule, and Hessians of a random sample
tell which share of the classes are true minima. m8_score.py describes these steps in detail.

Minima of CREST that are not the compound of the input, by its bonds, its stereochemistry or the
arrangement of the donors around the metal, do not count. PyConSolv does not search for them. The
column ratio_all shows what happens if they do count in favour of CREST.

usage: m9_compare.py crest PANEL PARALLEL THREADS [NAME...]
       m9_compare.py search PANEL FRACTION PARALLEL WORKERS [NAME...]
       m9_compare.py verify PANEL WORKERS [NAME...]
       m9_compare.py table PANEL OUTPUT.csv [NAME...]
"""

import csv
import gzip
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
from functools import partial
from pathlib import Path

import numpy as np

from m8_crest import CREST, read_ensemble
from m8_score import (
    FAILED,
    MARGIN,
    SAMPLE,
    SECOND_TEST,
    WINDOW,
    capped,
    coverage,
    geometric,
    interval,
    new_rotamers,
    pooled,
    strata,
)
from m8_search import check_programs
from PyConSolv.ensemble import Options, backends, workflow

ROOT = Path(os.environ.get("M9_ROOT", "runs/m9")).resolve()
SOLVENT, SEED, SECOND = "dichloromethane", 59083, 59084
WINDOWS = (1.0, 2.0, 3.0)
TIMEOUT = 3600


def panel(folder):
    """Path, charge and solvent of every complex."""
    folder = Path(folder).resolve()
    rows = json.loads((folder / "panel.json").read_text())["panel"]
    return {r["name"]: (str(folder / f"{r['name']}.xyz"), r["charge"], r.get("solvent", SOLVENT)) for r in rows}


def options(complex_, **more):
    path, charge, solvent = complex_
    return Options(xyz=path, charge=charge, refine="gfn2", solvent=solvent, explore=1, **more)


def measured(command, folder, log, threads=1):
    """Exit code, CPU and wall time of a program."""
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    before, start = resource.getrusage(resource.RUSAGE_CHILDREN), time.perf_counter()
    with open(log, "wb") as stream:
        done = subprocess.run(command, cwd=folder, stdout=stream, stderr=subprocess.STDOUT, env=env)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    return done.returncode, cpu, time.perf_counter() - start


def calls(log):
    """Energy and gradient evaluations that CREST counted."""
    found = re.findall(r"Total number of energy\+grad calls:\s+(\S+)", log)
    return round(float(found[-1]))


def crest(job):
    name, complex_, threads = job
    path, charge, solvent = complex_
    out = ROOT / "crest" / f"{name}.json"
    if out.exists():
        return name, "exists"
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [str(CREST), "input.xyz", "--imtdgc", "--gfn2", "-T", str(threads)]
    command += ["--alpb", backends.SOLVENTS[solvent]]
    command += ["--chrg", str(charge)] if charge else []
    system, _ = workflow.setup(options(complex_))
    for attempt in (1, 2):
        with tempfile.TemporaryDirectory(prefix="m9-crest-") as tmp:
            shutil.copy(path, Path(tmp) / "input.xyz")
            code, cpu, wall = measured(command, tmp, Path(tmp) / "log", threads)
            shutil.copy(Path(tmp) / "log", out.with_name(f"{name}-{attempt}.log"))
            text = (Path(tmp) / "log").read_text(errors="replace")
            if code or "CREST terminated normally" not in text:
                continue
            rows = read_ensemble(Path(tmp) / "crest_conformers.xyz", system.elements)
            rotamers = (Path(tmp) / "crest_rotamers.xyz").read_bytes()
            out.with_name(f"{name}-rotamers.xyz.gz").write_bytes(gzip.compress(rotamers))
        result = dict(name=name, command=command, cpu=cpu, wall=wall, calls=calls(text), rows=rows)
        out.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
        out.with_suffix(".tmp").replace(out)
        return name, f"{len(rows)} conformers, {result['calls']} calls, {cpu:.0f} s CPU"
    out.with_suffix(".failed").write_text(f"exit code {code}\n")
    return name, "failed twice"


def search(job):
    name, complex_, budget, workers = job
    path, charge, solvent = complex_
    out = ROOT / "search" / name
    if (out / "cost.json").exists():
        return name, "exists"
    errors = []
    for seed in (SEED, SECOND):
        with tempfile.TemporaryDirectory(prefix="m9-search-") as tmp:
            folder = Path(tmp) / "run"
            command = [sys.executable, "-m", "PyConSolv.ensemble", "--xyz", path, "--charge", str(charge)]
            command += ["--refine", "gfn2", "--solvent", solvent, "--explore", str(budget)]
            command += ["--seed", str(seed), "--workers", str(workers), "--output", str(folder)]
            code, cpu, wall = measured(command, None, Path(tmp) / "log")
            if code:
                errors.append((Path(tmp) / "log").read_text(errors="replace")[-1000:])
                continue
            history = json.loads((folder / "summary.json").read_text())["stages"][0]["history"]
            out.mkdir(parents=True, exist_ok=True)
            for file in ("search", "summary", "manifest", "molecule"):
                shutil.copy(folder / f"{file}.json", out)
            cost = dict(seed=seed, budget=budget, calls=history[-1]["cost"], cpu=cpu, wall=wall, errors=errors)
        (out / "cost.json").write_text(json.dumps(cost, indent=1))
        return name, f"{cost['calls']:.0f} calls, {cpu:.0f} s CPU"
    out.mkdir(parents=True, exist_ok=True)
    (out / "failed.json").write_text(json.dumps(errors, indent=1))
    return name, "failed twice"


# Verification ----------------------------------------------------------------------------------


def optimize(job):
    """Very tight GFN2 minimum as (energy, geometry, issue), or the reason why there is none.

    The issue tells why the minimum is another compound than the input. It is empty if it is not.
    """
    complex_, x, frequencies = job
    chosen = options(complex_, frequencies=frequencies)
    system, rule = workflow.setup(chosen)
    info = backends.describe("gfn2", chosen, system.elements)
    for _ in range(2):
        with tempfile.TemporaryDirectory(prefix="m9-score-") as tmp:
            try:
                result = backends.optimize(Path(tmp), info, system.elements, np.array(x), TIMEOUT)
            except backends.SaddlePoint as saddle:
                return dict(x=saddle.x.tolist(), mode=saddle.mode.tolist())
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired):
                continue
        x, issue = judged(system, rule, result["x"])
        return result["energy"], x.tolist(), issue
    return "crashed"


def judged(system, rule, x):
    """A structure and why it is another compound than the input.

    The reason is empty if the structure is a conformer of the input, apart from the names of
    equivalent atoms, which are then exchanged.
    """
    x = np.asarray(x)
    issue = system.validated(x)
    other = rule.relabelled(x) if issue else None
    return (x, issue) if other is None else (other, "")


def holds_minimum(job):
    """Does a class contain a true minimum? None if the Hessian failed twice."""
    complex_, x = job
    result = optimize((complex_, x, True))
    if isinstance(result, str):
        return None
    same = workflow.setup(options(complex_))[1].equivalent
    if not isinstance(result, dict):
        return bool(not result[2] and same(np.array(x), np.array(result[1])))
    saddle, mode = np.array(result["x"]), np.array(result["mode"])
    step = 0.4 * mode / np.linalg.norm(mode, axis=1).max()
    for side in (1, -1):
        end = optimize((complex_, (saddle + side * step).tolist(), True))
        if isinstance(end, tuple) and not end[2] and same(np.array(x), np.array(end[1])):
            return True
    return False


def verify(name, complex_, pool):
    out = ROOT / "verified" / f"{name}.json"
    if out.exists():
        return "exists"
    source, folder = ROOT / "crest" / f"{name}.json", ROOT / "search" / name
    if not (source.exists() and (folder / "cost.json").exists()):
        return "waits for a search"
    crest, cost = json.loads(source.read_text()), json.loads((folder / "cost.json").read_text())
    code = json.loads((folder / "manifest.json").read_text())["code"]
    if code != workflow._fingerprint(options(complex_), [])["code"]:
        raise RuntimeError(f"{folder} comes from another version of the search")
    ours = json.loads((folder / "search.json").read_text())
    system, rule = workflow.setup(options(complex_))
    with tempfile.TemporaryDirectory() as tmp:
        plain = Path(tmp) / "rotamers.xyz"
        plain.write_bytes(gzip.decompress(source.with_name(f"{name}-rotamers.xyz.gz").read_bytes()))
        rotamers = read_ensemble(plain, system.elements)
    for r in crest["rows"] + rotamers:
        x, r["issue"] = judged(system, rule, r["x"])
        r["x"] = x.tolist()
    changed = [bool(r["issue"]) for r in crest["rows"]]
    valid = [r["energy"] for r, other in zip(crest["rows"], changed) if not other]
    limit = min(valid or [r["energy"] for r in crest["rows"]]) + WINDOW + MARGIN
    listed, rotamers = ([r for r in rows if r["energy"] <= limit] for rows in (crest["rows"], rotamers))
    extra = new_rotamers(rotamers, listed, rule)
    starts = [r["x"] for r in listed + extra + ours]
    tight = list(pool.map(optimize, [(complex_, x, False) for x in starts], chunksize=2))
    source_ = ["crest"] * len(listed) + ["rotamer"] * len(extra) + [r["found_at"] for r in ours]
    done = [(*t, s) for t, s in zip(tight, source_) if isinstance(t, tuple)]
    others = pooled(rule, [(e, x, s) for e, x, issue, s in done if issue and isinstance(s, str)])
    rows, removed = pooled(rule, [(e, x, s) for e, x, issue, s in done if not issue]), 0
    while holds_minimum((complex_, rows[0]["x"])) is False:  # the window needs a true minimum
        rows, removed = rows[1:], removed + 1
    for r in rows:
        r["degeneracy"] = rule.degeneracy(np.array(r["x"]))
    floor, rng, shares = rows[0]["energy"], np.random.default_rng(5), {}
    for label, ids in strata([r for r in rows if r["energy"] <= floor + WINDOW]).items():
        chosen = [ids[i] for i in rng.permutation(len(ids))[:SAMPLE]]
        checks = list(pool.map(holds_minimum, [(complex_, r["x"]) for r in chosen]))
        shares[label] = dict(
            sampled=sum(c is not None for c in checks),
            minima=sum(c is True for c in checks),
            crashed=checks.count(None),
        )
    reasons = {}
    for t, s in zip(tight, source_):
        issue = t if isinstance(t, str) else t[2]
        if issue:
            key = f"{'crest' if isinstance(s, str) else 'pyconsolv'}_{issue}"
            reasons[key] = reasons.get(key, 0) + 1
    result = dict(
        name=name,
        rows=rows,
        others=others,
        shares=shares,
        removed_below_the_lowest_minimum=removed,
        failed=reasons,
        crest=dict(calls=crest["calls"], cpu=crest["cpu"], conformers=len(crest["rows"]), changed=sum(changed), listed=len(listed), filed=len(extra)),
        pyconsolv=cost,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
    out.with_suffix(".tmp").replace(out)
    return "verified"


def with_others(d):
    """Ratio if the other compounds that CREST found count as conformers that PyConSolv missed."""
    lowest = min(r["energy"] for r in d["rows"] + d["others"])
    low = [r for r in d["rows"] if r["energy"] <= lowest + WINDOW]
    others = sum(r["energy"] <= lowest + WINDOW for r in d["others"])
    crest = sum(r["crest"] or r["rotamer"] for r in low)
    ours = sum(r["found_at"] is not None and r["found_at"] <= d["pyconsolv"]["budget"] for r in low)
    return capped(ours, crest + others), others


def table(output, names):
    records, lost = [], [n for n in names if (ROOT / "crest" / f"{n}.failed").exists()]
    if lost:
        print("Left out because CREST failed twice:", *lost)
    for name in names:
        if name in lost:
            continue
        if (ROOT / "search" / name / "failed.json").exists():
            records.append(dict(name=name, ratio=FAILED, early=FAILED, ratio_all=FAILED))
            continue
        d = json.loads((ROOT / "verified" / f"{name}.json").read_text())
        # A search checks its budget between batches. What it finds after that does not count.
        found = partial(coverage, d, limit=d["pyconsolv"]["budget"])
        crest_share, mine, total = found()
        row = dict(name=name, minima=round(total, 1), crest=crest_share, pyconsolv=mine, ratio=capped(mine, crest_share))
        row["early"] = capped(coverage(d, limit=SECOND_TEST * d["crest"]["calls"])[1], crest_share)
        for w in WINDOWS[:-1]:
            row[f"crest_{w:.0f}"], row[f"pyconsolv_{w:.0f}"], _ = found(window=w)
        row["crest_weighted"], row["pyconsolv_weighted"], _ = found(weighted=True)
        spent = d["pyconsolv"]["calls"] + d["pyconsolv"]["budget"] * len(d["pyconsolv"]["errors"])
        row.update(crest_calls=d["crest"]["calls"], calls=round(spent), call_share=spent / d["crest"]["calls"])
        row.update(crest_cpu=round(d["crest"]["cpu"]), cpu=round(d["pyconsolv"]["cpu"]))
        row.update(crest_conformers=d["crest"]["conformers"], crest_changed=d["crest"]["changed"])
        row["ratio_all"], row["others"] = with_others(d)
        row.update({f"minima_{k}": f"{v['minima']}/{v['sampled']}" for k, v in d["shares"].items()})
        records.append(row)
    done = [r for r in records if "minima" in r]
    with open(output, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=done[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in records)
    print(*(f"{r['name']} failed twice, ratio {FAILED}" for r in records if r not in done), sep="\n")
    for r in done:
        print(
            f"{r['name']:8s} {r['minima']:6.0f} minima  CREST {100 * r['crest']:5.1f}%  PyConSolv {100 * r['pyconsolv']:5.1f}%"
            f"  ratio {r['ratio']:.2f}  evaluations {100 * r['call_share']:.0f}%  CPU {100 * r['cpu'] / r['crest_cpu']:.0f}%"
            f"  other compounds of CREST {r['others']}, with them {r['ratio_all']:.2f}"
        )
    if len(done) > 1:
        for label, key in (
            ("coverage ratio", "ratio"),
            (f"after {SECOND_TEST:.0%} of the evaluations of CREST", "early"),
            ("with other compounds of CREST", "ratio_all"),
        ):
            print("%-42s %.3f [%.3f, %.3f]" % (label, *geometric([r[key] for r in records])))
        for label, share in (
            ("evaluations, PyConSolv/CREST", [r["call_share"] for r in done]),
            ("CPU time, PyConSolv/CREST", [r["cpu"] / r["crest_cpu"] for r in done]),
        ):
            print("%-42s %.3f [%.3f, %.3f]" % (label, *geometric(share)))
        for label, end in (("3 kcal/mol", ""), ("2 kcal/mol", "_2"), ("1 kcal/mol", "_1"), ("Boltzmann-weighted", "_weighted")):
            a, b = (100 * np.array([r[k + end] for r in done]) for k in ("pyconsolv", "crest"))
            change = "%+.1f [%+.1f, %+.1f]" % interval(a - b)
            print(f"{label:19s} CREST {b.mean():5.1f}%  PyConSolv {a.mean():5.1f}%  difference {change}")


if __name__ == "__main__":
    mode, complexes, rest = sys.argv[1], panel(sys.argv[2]), sys.argv[3:]
    count = dict(crest=2, search=3, verify=1, table=1)[mode]
    settings, names = rest[:count], rest[count:] or list(complexes)
    if mode != "table":
        check_programs()
    if mode == "crest":
        jobs, work, parallel = [(n, complexes[n], int(settings[1])) for n in names], crest, int(settings[0])
    elif mode == "search":
        jobs, work, parallel = [], search, int(settings[1])
        for n in names:
            done = ROOT / "crest" / f"{n}.json"
            if done.exists():
                budget = round(float(settings[0]) * json.loads(done.read_text())["calls"])
                jobs.append((n, complexes[n], budget, int(settings[2])))
            else:
                print(n, "has no finished CREST run")
    if mode in ("crest", "search"):
        with ProcessPoolExecutor(parallel) as pool:
            for name, status in pool.map(work, jobs):
                print(name, status, flush=True)
    elif mode == "verify":
        with ProcessPoolExecutor(int(settings[0])) as pool:
            for n in names:
                print(n, verify(n, complexes[n], pool), flush=True)
    else:
        table(settings[0], names)
