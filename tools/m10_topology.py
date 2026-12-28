"""M10: the comparison with CREST without conformers that CREST removes because of their bonds.

CREST compares the bonds of its structures with those of its input and removes structures with any
difference. It derives the bonds from distances, and around a metal, a tenth of an angstrom can decide.
It, therefore, also removes conformers that have all bonds of the input, and counting them favours
PyConSolv (first amendment in docs/m10-protocol.md).

This script passes every conformer within the window alone through this step of CREST, with the start
structure as the input. A conformer that only PyConSolv found and that CREST removes does not count for
either program. The conformers that CREST found all count. The step would remove some of them, too, after
the last optimization of the scoring. Their number is printed. The recount, therefore, favours CREST.
The window still starts at the lowest conformer of all.

A complex without any conformer left is left out and named. The usual ratio of the other complexes is
printed for comparison.

usage: m10_topology.py PANEL [NAME...]      (after m9_compare.py verify, with the same M9_ROOT and M8_CREST)
"""

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from m8_crest import CREST
from m8_score import FAILED, WINDOW, capped, coverage, geometric, strata
from m9_compare import ROOT, panel
from m9_panel import write_xyz
from m10_bonds import remaining

from PyConSolv.ensemble.backends import HARTREE
from PyConSolv.ensemble.complexes import read_xyz

PARALLEL = 8


def removed(job):
    """Does CREST remove a structure because of its bonds, or because a part of it has come off?"""
    elements, start, row = job
    command = [str(CREST), "input.xyz", "--cregen", "one.xyz", "--ewin", "1000", "-T", "1"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="m10-topology-") as tmp:
        write_xyz(Path(tmp) / "input.xyz", elements, start, "")
        write_xyz(Path(tmp) / "one.xyz", elements, np.array(row["x"]), f"{row['energy'] / HARTREE:.8f}")
        done = subprocess.run(command, cwd=tmp, capture_output=True, text=True, errors="replace", env=env)
    if any(f"number of {what}" in done.stdout for what in ("topology mismatches", "removed clashes")):
        return True
    if "bonds in reference structure" in done.stdout and "CREST terminated normally" in done.stdout:
        return False
    raise RuntimeError(f"the sorting of CREST failed: {done.stdout[-500:]}{done.stderr[-500:]}")


def recounted(d, elements, start, pool):
    """Coverage of CREST and PyConSolv, and the numbers of removed and of all conformers.

    The numbers are given for those that only PyConSolv found, which do not count, and for those of CREST.
    """
    floor = min(r["energy"] for r in d["rows"])
    found = strata([r for r in d["rows"] if r["energy"] <= floor + WINDOW])
    alone, theirs = found["pyconsolv"], found["crest"] + found["both"]
    out, also = (list(pool.map(removed, [(elements, start, r) for r in rows])) for rows in (alone, theirs))
    gone = {id(r) for r, flag in zip(alone, out, strict=True) if flag}
    crest, ours, _ = remaining(d, [id(r) in gone for r in d["rows"]])
    return crest, ours, (sum(out), len(out)), (sum(also), len(also))


if __name__ == "__main__":
    complexes, ratios, usual, empty = panel(sys.argv[1]), [], [], []
    with ThreadPoolExecutor(PARALLEL) as pool:
        for name in sys.argv[2:] or complexes:
            if (ROOT / "search" / name / "failed.json").exists():
                ratios.append(FAILED)
                usual.append(FAILED)
                continue
            source = ROOT / "verified" / f"{name}.json"
            if not source.exists():
                print(f"{name:8s} has not been scored")
                continue
            d = json.loads(source.read_text())
            crest, ours, *numbers = recounted(d, *read_xyz(complexes[name][0]), pool)
            before = capped(*coverage(d, limit=d["pyconsolv"]["budget"])[1::-1])
            words = "%-8s removed %4d of %4d only by PyConSolv, %4d of %4d of CREST" % (name, *numbers[0], *numbers[1])
            if crest is None:
                print(f"{words}  ratio {before:.2f}, no other conformers")
                empty.append(name)
                continue
            ratios.append(capped(ours, crest))
            usual.append(before)
            shares = f"CREST {100 * crest:5.1f}%  PyConSolv {100 * ours:5.1f}%"
            print(f"{words}  ratio {before:.2f}  recount: {shares}  ratio {ratios[-1]:.2f}", flush=True)
    if empty:
        print("left out, because no conformer is left:", *empty)
    if len(ratios) > 1:
        print(f"for the same {len(ratios)} complexes")
        print("all conformers                             %.3f [%.3f, %.3f]" % tuple(geometric(usual)))
        print("without those that CREST removes           %.3f [%.3f, %.3f]" % tuple(geometric(ratios)))
