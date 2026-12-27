"""M10: the comparison without the complexes for which CREST needs the fix.

CREST 3.1.0 can read and write outside its memory in the step that turns X-H groups. The comparison uses
a program with a fix (docs/m10-protocol.md). This script finds the complexes for which it matters and
gives the coverage ratio of the others.

M10_ASAN is CREST 3.1.0 without the fix, built with AddressSanitizer, which stops a program at the first
such access. It runs the step (--xhrotors) for the start structure and for the lowest conformer of CREST.
The published program can finish a complex if both runs end normally. Two settings avoid reports that
have nothing to do with this error: CREST compares arguments of one character with longer names
(strict_memcmp=0, -T 02). setarch -R switches off random addresses, with which AddressSanitizer of GCC 13
does not work on new versions of Linux.

usage: m10_exposure.py PANEL OUTPUT.csv [NAME...]     (after m9_compare.py verify, with the same M9_ROOT)
"""

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from m9_compare import ROOT, panel, table
from m9_panel import write_xyz

from PyConSolv.ensemble import backends
from PyConSolv.ensemble.complexes import read_xyz

ASAN = Path(os.environ.get("M10_ASAN", "runs/m10/crest-3.1.0-asan/crest")).resolve()
PARALLEL, TIMEOUT = 8, 3600


def structures(name, complex_):
    """The start structure and the lowest conformer of CREST."""
    elements, x = read_xyz(complex_[0])
    rows = json.loads((ROOT / "crest" / f"{name}.json").read_text())["rows"]
    return elements, [x, min(rows, key=lambda r: r["energy"])["x"]]


def ends_normally(job):
    """Does the step with the error end for a structure, without a report of AddressSanitizer?"""
    elements, x, charge, solvent = job
    command = ["setarch", "-R", str(ASAN), "input.xyz", "--xhrotors", "--gfn2", "-T", "02"]
    command += ["--alpb", backends.SOLVENTS[solvent]] + (["--chrg", str(charge)] if charge else [])
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0:strict_memcmp=0", OMP_NUM_THREADS="2")
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="m10-exposure-") as tmp:
        write_xyz(Path(tmp) / "input.xyz", elements, x, "")
        with open(Path(tmp) / "log", "wb") as log:
            try:
                subprocess.run(command, cwd=tmp, stdout=log, stderr=log, env=env, timeout=TIMEOUT)
            except subprocess.TimeoutExpired:  # a crashed CREST can hang
                return False
        text = (Path(tmp) / "log").read_text(errors="replace")
    return "AddressSanitizer" not in text and "CREST terminated normally" in text


if __name__ == "__main__":
    complexes, output = panel(sys.argv[1]), sys.argv[2]
    names = [n for n in sys.argv[3:] or complexes if (ROOT / "crest" / f"{n}.json").exists()]
    jobs = []
    for n in names:
        elements, both = structures(n, complexes[n])
        jobs += [(elements, x, *complexes[n][1:]) for x in both]
    with ThreadPoolExecutor(PARALLEL) as pool:
        ends = list(pool.map(ends_normally, jobs))
    for k, n in enumerate(names):
        words = ["ends normally" if e else "memory error" for e in ends[2 * k : 2 * k + 2]]
        print(f"{n:8s} start structure: {words[0]}, lowest conformer of CREST: {words[1]}", flush=True)
    others = [n for k, n in enumerate(names) if all(ends[2 * k : 2 * k + 2])]
    if others:
        table(output, others)
    else:
        print("the published program can finish none of them")
