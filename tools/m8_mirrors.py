"""Rescore the recorded M4 and M6 panels with each conformer and its mirror image counted once.

CREST lists one of the two, PyConSolv listed both, and the published scores counted them as two
classes. All panel molecules are achiral, so the images always have the same energy. This script
only reads recorded results. Load ORCA 6.0.0, whose checksum identifies the stored DFT energies.
"""

import csv
import json
import sys

import numpy as np

import m4_compare
from m4_compare import Identity, Options, grouped, load_molecule
from PyConSolv.ensemble import backends
from PyConSolv.ensemble.workflow import _checksum

M4 = dict(m4_compare.PANEL), m4_compare.SEEDS, m4_compare.ARMS, m4_compare.ROOT
import m6_panel  # noqa: E402  changes the constants of m4_compare

M6 = m6_panel.PANEL, m6_panel.SEEDS, m6_panel.ARMS, m6_panel.ROOT


def stored_dft(mol, groups, root, sha):
    """Recorded r2SCAN-3c energies of the class representatives, see m4_dft.py."""
    energies = []
    for g in groups:
        text = "! r2SCAN-3c TightSCF SP\n%maxcore 1000\n* xyz 0 1\n"
        rows = zip([a.GetSymbol() for a in mol.GetAtoms()], g["x"])
        text += "".join(e + " " + " ".join(map(str, row)) + "\n" for e, row in rows) + "*\n"
        path = root / "dft" / (_checksum([text, sha]) + ".json")
        energies.append(json.loads(path.read_text())["energy"])
    return np.array(energies)


def coverage(panel, merged, sha=None):
    """Coverage in percent by (molecule, seed, arm)."""
    molecules, seeds, arms, root = panel
    out = {}
    for name, smiles in molecules.items():
        mol = load_molecule(Options(smiles=smiles))
        runs = {
            (seed, arm): json.loads((root / "scored" / f"{name}-{seed}-{arm}.json").read_text())
            for seed in seeds
            for arm in arms
        }
        rows = [r for run in runs.values() for r in run["rows"]]
        groups = grouped(rows, Identity(mol, merge_mirrors=merged))
        energy = np.array([g["energy"] for g in groups])
        if sha:
            energy = stored_dft(mol, groups, root, sha)
        low = np.flatnonzero(energy <= energy.min() + 3)
        member = {key: i for i, g in enumerate(groups) for key in g["members"]}
        for (seed, arm), run in runs.items():
            found = {member[r["id"]] for r in run["rows"] if r["id"] in member}
            out[name, seed, arm] = 100 * len(found.intersection(low.tolist())) / len(low)
    return out


def interval(table, a, b, molecules, seeds):
    delta = [np.mean([table[m, s, a] - table[m, s, b] for s in seeds]) for m in molecules]
    draws = np.random.default_rng(8191).choice(delta, (50000, len(delta))).mean(1)
    return np.mean(delta), *np.percentile(draws, [2.5, 97.5])


if __name__ == "__main__":
    sha = backends.digest(backends.executable("orca"))
    records = []
    cases = [
        ("M4 GFN2", M4, None, [("pyconsolv", "standard"), ("pyconsolv", "rdkit")]),
        ("M4 DFT", M4, sha, [("pyconsolv", "standard"), ("pyconsolv", "rdkit")]),
        ("M6 GFN2", M6, None, [("combined", "standard"), ("energy", "standard"), ("flow", "energy"),
                               ("flow", "shuffled")]),
    ]  # fmt: skip
    for title, panel, key, pairs in cases:
        molecules, seeds, arms, _ = panel
        tables = {merged: coverage(panel, merged, key) for merged in (False, True)}
        print(title)
        for arm in arms:
            means = [np.mean([v for k, v in t.items() if k[2] == arm]) for t in tables.values()]
            print(f"   {arm:10s} published {means[0]:5.1f}  mirror images merged {means[1]:5.1f}")
        for a, b in pairs:
            values = [interval(t, a, b, molecules, seeds) for t in tables.values()]
            text = "  ".join("%+.1f [%+.1f, %+.1f]" % v for v in values)
            print(f"   {a} - {b}: published, merged: {text}")
        for (name, seed, arm), v in tables[False].items():
            merged = tables[True][name, seed, arm]
            records.append([title, name, seed, arm, f"{v:.2f}", f"{merged:.2f}"])
    with open(sys.argv[1] if len(sys.argv) > 1 else "docs/m8-mirrors.csv", "w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["panel", "name", "seed", "arm", "published", "merged"])
        writer.writerows(records)
