"""M10: the comparison with CREST without conformers that have a new bond to the metal.

In some conformers, a free donor atom or a C-H bond has bound to the metal. The search keeps them, and
m9_compare.py counts them like any other. CREST compares the bonds of its structures with those of its
input and can remove such conformers, so counting them could favour PyConSolv. Here, they do not count
for either program. The window still starts at the lowest conformer of all, because both programs
searched there.

usage: m10_bonds.py PANEL [NAME...]      (after m9_compare.py verify, with the same M9_ROOT)
"""

import json
import sys

import numpy as np
from m8_score import FAILED, WINDOW, capped, geometric, strata
from m9_compare import ROOT, options, panel

from PyConSolv.ensemble import workflow


def remaining(d, new):
    """Coverage of CREST and PyConSolv without the rows for which `new` is true, and the number of rows left out."""
    floor, budget = min(r["energy"] for r in d["rows"]), d["pyconsolv"]["budget"]
    low = [(r, flag) for r, flag in zip(d["rows"], new, strict=True) if r["energy"] <= floor + WINDOW]
    crest = ours = total = 0.0
    for label, rows in strata([r for r, flag in low if not flag]).items():
        s = d["shares"].get(label, {})
        keep = s["minima"] / s["sampled"] if s.get("sampled") else 1.0  # share of true minima
        total += keep * len(rows)
        crest += keep * len(rows) * (label != "pyconsolv")
        if label != "crest":
            ours += keep * sum(r["found_at"] <= budget for r in rows)
    left_out = sum(flag for _, flag in low)
    return (crest / total, ours / total, left_out) if total else (None, None, left_out)


if __name__ == "__main__":
    complexes, ratios = panel(sys.argv[1]), []
    for name in sys.argv[2:] or complexes:
        if (ROOT / "search" / name / "failed.json").exists():
            ratios.append(FAILED)
            continue
        source = ROOT / "verified" / f"{name}.json"
        if not source.exists():
            print(f"{name:8s} has not been scored")
            continue
        d = json.loads(source.read_text())
        system = workflow.setup(options(complexes[name]))[0]
        crest, ours, left_out = remaining(d, [bool(system.also_bound(np.array(r["x"]))) for r in d["rows"]])
        if crest is None:
            print(f"{name:8s} has no other conformers and is left out")
            continue
        ratios.append(capped(ours, crest))
        print(f"{name:8s} {left_out:4d} left out  CREST {100 * crest:5.1f}%  PyConSolv {100 * ours:5.1f}%  ratio {ratios[-1]:.2f}")
    print("without new bonds to the metal: %.3f [%.3f, %.3f]" % tuple(geometric(ratios)), f"for {len(ratios)} complexes")
