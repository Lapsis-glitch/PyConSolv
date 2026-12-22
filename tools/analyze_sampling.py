"""Offline scoring, deliberately outside method clocks."""

import json, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.stats import t
from rdkit import Chem
from PyConSolv.sampling.molecule import distances, System
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RADII = (0.15, 0.25, 0.5)


def match(matrix, radius):
    if not matrix.size:
        return 0
    return int(
        sum(
            maximum_bipartite_matching(csr_matrix(matrix <= radius), perm_type="column")
            >= 0
        )
    )


def representatives(matrix, indices, radius):
    chosen = []
    for i in indices:
        if not chosen or np.all(matrix[i, chosen] > radius):
            chosen.append(i)
    return chosen


def write(writer, s, row, key):
    m = s.at(np.array(row["x"]))
    m.SetProp("_Name", key)
    for k in ("label", "energy", "residual"):
        m.SetProp(k, str(row[k]))
    writer.write(m)


def heavy(rows, n):
    return np.array([r["x"][:n] for r in rows])


def pairwise(x, ys):
    return np.array([distances(a, ys) for a in x]).reshape(len(x), len(ys))


def score(rows, refs, n, cut, updated):
    trans = "t" * (n - 3)
    known = {r["label"] for r in refs}
    revised = {r["label"] for r in refs if r["energy"] <= updated}
    low = [r for r in rows if not r["reason"] and r["energy"] <= cut]
    xyz = heavy(low, n)
    within = pairwise(xyz, xyz)
    cross = pairwise(xyz, heavy(refs, n))
    for i, r in enumerate(low):
        k = cross[i].argmin()
        r["nearest_A"] = cross[i, k]
        r["reference_match"] = refs[k]["id"] if cross[i, k] <= 0.25 else ""
        r["nearest_label"] = refs[k]["label"]

    def metrics(subset):
        hits = [r for r in subset if not r["reason"] and r["energy"] <= cut]
        codes = {r["label"] for r in hits}
        out = dict(
            unique=len(codes),
            recall=len(codes & known) / len(known),
            excluding_trans=len((codes & known) - {trans}) / (len(known) - 1),
            accepted=len([r for r in subset if not r["reason"]]),
            attempted=len(subset),
            updated_recall=len(
                {r["label"] for r in hits if r["energy"] <= updated} & revised
            )
            / max(len(revised), 1),
        )
        order = sorted(range(len(hits)), key=lambda i: hits[i]["energy"])
        for rad in RADII:
            idx = representatives(within, order, rad)
            cols = [j for j, r in enumerate(refs) if r[f"rep{rad}"]]
            out[f"geom{rad}"] = match(cross[np.ix_(idx, cols)], rad) / len(cols)
            out[f"count{rad}"] = len(idx)
        return out

    return metrics


def summarize(df, keys, values):
    records = []
    for key, block in df.groupby(keys):
        for v in values:
            col = block[v]
            mean, sd = col.mean(), col.std()
            half = t.ppf(0.975, len(col) - 1) * sd / np.sqrt(len(col))
            records.append(
                {
                    **dict(zip(keys, key)),
                    "metric": v,
                    "mean": mean,
                    "sd": sd,
                    "lo": mean - half,
                    "hi": mean + half,
                }
            )
    return pd.DataFrame(records)


def analyze(root):
    root = Path(root)
    load = lambda f: json.loads((root / (f + ".json")).read_text())
    cfg = load("manifest")
    attempts = []
    reference = []
    scores = []
    times = []
    info = []
    novel = []
    refwriter = Chem.SDWriter(str(root / "reference.sdf"))
    writer = Chem.SDWriter(str(root / "discovered.sdf"))
    for name in cfg["systems"]:
        grid = load(name + "-grid")
        rows = [r for seed in cfg["seeds"] for r in load(f"{name}-{seed}")]
        for i, r in enumerate(grid):
            r.update(system=name, id=f"{name}-grid-{i}")
        minimum = min(r["energy"] for r in grid if not r["reason"])
        cut = minimum + 3
        best = min(r["energy"] for r in rows if not r["reason"])
        updated = min(best, minimum) + 3
        refs = sorted(
            (r for r in grid if not r["reason"] and r["energy"] <= cut),
            key=lambda r: r["energy"],
        )
        n = len(refs[0]["label"]) + 3
        s = System(Chem.AddHs(Chem.MolFromSmiles("C" * n)))
        xyz = heavy(refs, n)
        D = pairwise(xyz, xyz)
        counts = {}
        for rad in RADII:
            idx = representatives(D, range(len(refs)), rad)
            counts[str(rad)] = len(idx)
            for i, r in enumerate(refs):
                r[f"rep{rad}"] = i in idx
        known = {r["label"] for r in refs}
        for r in refs:
            if r["rep0.25"]:
                write(refwriter, s, r, r["id"])
        info.append(
            dict(
                system=name,
                grid=len(grid),
                accepted=sum(not r["reason"] for r in grid),
                minimum=minimum,
                cut=cut,
                best=best,
                updated=updated,
                bins=len(known),
                **counts,
            )
        )
        for (seed, method), group in itertools.groupby(
            rows, key=lambda r: (r["seed"], r["method"])
        ):
            data = list(group)
            base = dict(system=name, seed=seed, method=method)
            metrics = score(data, refs, n, cut, updated)
            for axis, points in [
                ("attempt", [1, 4, 8, 16, 32]),
                ("cumulative_s", cfg["times"]),
                ("warm_s", cfg["times"]),
            ]:
                for point in points:
                    if data[-1][axis] >= point:
                        subset = [r for r in data if r[axis] <= point]
                        scores.append(
                            dict(**base, axis=axis, budget=point, **metrics(subset))
                        )
            seen = set()
            target = None
            reps = {}
            for r in data:
                r["id"] = f"{name}-{seed}-{method}-a{r['attempt']}"
                r["low"] = not r["reason"] and r["energy"] <= cut
                if r["attempt"] > cfg["attempts"] or r["reason"]:
                    continue
                k = r["geometry_id"]
                if k not in reps or reps[k]["energy"] > r["energy"]:
                    reps[k] = r
                if r["low"] and r["label"] in known:
                    seen.add(r["label"])
                if target is None and len(seen) >= 0.10 * len(known):
                    target = r["cumulative_s"]
            for key, r in reps.items():
                write(writer, s, r, key)
            times.append(
                dict(
                    **base,
                    reached=target is not None,
                    seconds=(
                        target
                        if target is not None
                        else data[cfg["attempts"] - 1]["cumulative_s"]
                    ),
                )
            )
        outliers = [
            r
            for r in rows
            if r["low"] and (r["label"] not in known or not r.get("reference_match"))
        ]
        reviewed = []
        for r in sorted(outliers, key=lambda r: r["energy"]):
            x = np.array(r["x"])
            if reviewed and min(distances(x[:n], reviewed)) <= 0.15:
                continue
            reviewed.append(x[:n])
            check = s.relax(x)
            novel.append(
                dict(
                    system=name,
                    id=r["id"],
                    label=r["label"],
                    nearest=r["nearest_label"],
                    distance=r["nearest_A"],
                    energy=r["energy"],
                    residual=r["residual"],
                    recheck=check.reason or "ok",
                    delta=check.energy - r["energy"],
                    angles=np.rad2deg(s.angles(x)).round(2).tolist(),
                )
            )
        attempts.extend(rows)
        reference.extend(grid)
    writer.close()
    refwriter.close()

    def csv(data, f):
        pd.DataFrame(data).drop(columns=["x"], errors="ignore").to_csv(
            root / (f + ".csv"), index=False
        )

    csv(info, "denominators")
    csv(attempts, "attempts")
    csv(reference, "reference")
    csv(times, "time_to_10pct")
    csv(pd.DataFrame(novel,columns=["system","id","label","nearest","distance","energy","residual","recheck","delta","angles"]), "novel")
    medians=[]
    for (name,method),part in pd.DataFrame(times).groupby(["system","method"]):
        survival=1.
        median=None
        at_risk=len(part)
        for seconds,events in part.groupby("seconds"):
            survival*=1-events.reached.sum()/at_risk
            at_risk-=len(events)
            if survival<=.5+1e-12 and median is None:
                median=seconds
        medians.append(dict(system=name,method=method,KM_median_s=median,censored=int((~part.reached).sum())))
    csv(medians,"median_10pct")
    a = pd.DataFrame(attempts)
    a = a[a.attempt <= cfg["attempts"]]
    a.groupby(["system", "method", "reason"]).size().to_csv(root / "failures.csv")
    costs=[]
    for (name,method),part in a.groupby(["system","method"]):
        costs.append(dict(system=name,method=method,setup_s=part.setup_s.median(),hessian_s=part.hessian_s.median(),proposal_s=part.proposal_s.mean(),relax_s=part.relax_s.mean(),identity_s=part.identity_s.mean(),clip_rate=part.clipped.mean(),rms=np.sqrt((part.amplitude**2).mean()),accepted=(part.status=="ok").sum(),trans=part.label.str.fullmatch("t+").sum()))
    csv(costs,"costs")
    df = pd.DataFrame(scores)
    csv(df, "by_seed")
    keys = ["system", "method", "axis", "budget"]
    values = [
        "unique",
        "recall",
        "excluding_trans",
        "geom0.15",
        "geom0.25",
        "geom0.5",
        "count0.25",
        "updated_recall",
        "attempted",
    ]
    summary = summarize(df, keys, values)
    csv(summary, "summary")
    pairs = []
    for control in ["gaussian", "staggered", "etkdg", "full", "uniform"]:
        idx = ["system", "seed", "axis", "budget"]
        baseline = df[df.method == control].set_index(idx)
        diff = df.set_index(idx)
        delta = diff[values] - baseline[values].reindex(diff.index).to_numpy()
        delta["method"] = diff.method
        delta["control"] = control
        pairs.append(delta.reset_index())
    paired = pd.concat(pairs, ignore_index=True)
    csv(paired, "paired")
    csv(
        summarize(paired, keys + ["control"], ["recall", "geom0.25", "unique"]),
        "paired_summary",
    )
    fig, axes = plt.subplots(len(info), 3, figsize=(13, 3 * len(info)), squeeze=False)
    for line, name in zip(axes, cfg["systems"]):
        for ax, axis in zip(line, ["attempt", "cumulative_s", "warm_s"]):
            part = summary[
                (summary.system == name)
                & (summary.axis == axis)
                & (summary.metric == "recall")
            ]
            for m, g in part.groupby("method"):
                ax.plot(g.budget, g["mean"], ".-", label=m)
            ax.set(xlabel=axis, ylabel=name + " recall", ylim=(-0.02, 1.02))
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(root / "discovery.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    analyze(sys.argv[1])
