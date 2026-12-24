"""Figure of the comparison with CREST: coverage of each molecule, and mean coverage against cost.

usage: m8_figure.py TABLE.csv FIGURE...      (table of m8_score.py; one figure for each file name)
"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito colours
COLOUR = {"PyConSolv": "#0072B2", "CREST": "#D55E00"}
MARKER = {"PyConSolv": "o", "CREST": "D"}
CM = 1 / 2.54


def interval(values, draws=20000):
    """Mean and 95% bootstrap interval over the molecules, in percent."""
    values = 100 * np.asarray(values, float)
    picks = np.random.default_rng(5).integers(len(values), size=(draws, len(values)))
    return values.mean(), *np.quantile(values[picks].mean(1), [0.025, 0.975])


def main(table, figures):
    with open(table, newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: float(r["minima"]))
    plt.rcParams.update(
        {"font.size": 8, "axes.labelsize": 9, "legend.fontsize": 8, "pdf.fonttype": 42}
    )
    height = max(8.0, 3.0 + 0.32 * len(rows))
    size = (17.8 * CM, height * CM)
    fig, (left, right) = plt.subplots(1, 2, figsize=size, layout="constrained")

    place = np.arange(len(rows))
    share = {k: np.array([100 * float(r[k.lower()]) for r in rows]) for k in COLOUR}
    left.hlines(place, share["CREST"], share["PyConSolv"], color="0.75", lw=1.2, zorder=1)
    for name, colour in COLOUR.items():
        left.scatter(share[name], place, s=16, color=colour, marker=MARKER[name], label=name, zorder=2)
    left.set_yticks(place, [f"{float(r['minima']):,.0f}" for r in rows])
    left.set_ylim(-0.7, len(rows) - 0.3)
    left.set_xlim(0, 103)
    left.set_xlabel("Conformers found (%)")
    left.set_ylabel("Molecules, by number of low conformers")
    left.grid(axis="x", color="0.92", lw=0.6)
    left.set_axisbelow(True)

    points = sorted(float(k[3:]) for k in rows[0] if k.startswith("at_"))
    mean, low, high = np.array([interval([r[f"at_{p:g}"] for r in rows]) for p in points]).T
    style = {k: dict(color=COLOUR[k], marker=MARKER[k], ms=4, lw=1.2, label=k) for k in COLOUR}
    right.fill_between(points, low, high, color=COLOUR["PyConSolv"], alpha=0.2, lw=0)
    right.plot(points, mean, **style["PyConSolv"])
    middle, bottom, top = interval([r["crest"] for r in rows])
    error = [[middle - bottom], [top - middle]]
    right.errorbar([1.0], [middle], error, capsize=2.5, ls="none", **style["CREST"])
    right.set_xlim(0, 1.05)
    right.set_ylim(0, 103)
    right.set_xlabel("Evaluations relative to CREST")
    right.set_ylabel("Conformers found, mean over molecules (%)")
    right.grid(color="0.92", lw=0.6)
    right.set_axisbelow(True)
    right.legend(loc="lower right", frameon=False)
    for axis, label in ((left, "(a)"), (right, "(b)")):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_title(label, loc="left", fontweight="bold", fontsize=9)
    for path in figures:
        fig.savefig(path, dpi=300)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
