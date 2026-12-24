"""M8: survival when both routes have optimized the same number of structures.

This comparison was added after the results were known. It reads the table of m8_survival.py and looks up
how many low conformers the new search had found when it had optimized as many structures as the earlier
route with --merge-mirrors. Batches are not split, so the numbers differ by a few structures.

usage: m8_survival_first.py SURVIVAL.csv SEED SOLVENT
"""

import csv
import json
import sys

import numpy as np

from m8_score import VERIFIED, WINDOW, geometric, interval
from m8_search import ROOT as SEARCH

table, seed, solvent = sys.argv[1:]
shares, costs = [], []
for row in csv.DictReader(open(table, newline="")):
    label = f"{row['name']}-{seed}-{solvent}"
    pool = json.loads((VERIFIED / f"{label}.json").read_text())["rows"]
    history = json.loads((SEARCH / label / "summary.json").read_text())["stages"][0]["history"]
    limit = min(r["energy"] for r in pool) + WINDOW
    started = int(row["merged_started"])
    point = min(history, key=lambda h: abs(h["optimizations"] - started))
    found = sum(
        r["energy"] <= limit and r["found_at"] is not None and r["found_at"] <= point["cost"]
        for r in pool
    )
    new = found / point["optimizations"]
    shares.append([new, float(row["merged_share"]), float(row["default_share"])])
    costs.append([float(row["merged_cost"]), point["cost"]])
    print(f"{row['name']}: {started} structures {shares[-1][1]:.1%}, {point['optimizations']} structures {new:.1%}")
new, merged, default = 100 * np.array(shares).T
print(f"surviving structures: new {new.mean():.1f}%, merged {merged.mean():.1f}%, default {default.mean():.1f}%")
print("new - merged %+.1f [%+.1f, %+.1f] points" % interval(new - merged))
print("cost, new/merged %.2f [%.2f, %.2f]" % tuple(geometric(np.divide(*np.array(costs).T[::-1]))))
