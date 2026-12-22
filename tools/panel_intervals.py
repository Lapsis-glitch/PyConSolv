"""Descriptive paired bootstrap over molecules after averaging over seeds."""

from collections import defaultdict
import csv
import sys
import numpy as np


def difference(path, left, right, metric="recall"):
    with open(path) as stream:
        table = defaultdict(dict)
        for row in csv.DictReader(stream):
            key = (row["name"], row["seed"])
            if key in table[row["arm"]]:
                raise ValueError("Duplicate job")
            table[row["arm"]][key] = float(row[metric])
    a, b = table[left], table[right]
    if not a or a.keys() != b.keys():
        raise ValueError("Incomplete pairing")
    by_mol = defaultdict(list)
    for k in sorted(a):
        by_mol[k[0]].append(a[k] - b[k])
    delta = np.array([np.mean(v) for v in by_mol.values()])
    sampled = np.random.default_rng(8191).choice(delta, (50000, len(delta))).mean(1)
    return (100 if metric == "recall" else 1) * np.array(
        [delta.mean(), *np.percentile(sampled, [2.5, 97.5])]
    )


if __name__ == "__main__":
    path, left, *others = sys.argv[1:]
    for right in others:
        print(left, right, difference(path, left, right).round(2))
