"""Score complete panels against their pooled observed GFN2 minima."""

import csv
import json
from statistics import median, mean

from m4_compare import ARMS, PANEL, ROOT, SEEDS, Identity, Options, grouped, load_molecule


def scores(root, panel, seeds, arms):
    for name, smiles in panel.items():
        runs = []
        for seed in seeds:
            for arm in arms:
                r = json.loads((root / f"{name}-{seed}-{arm}.json").read_text())
                if (r["name"], r["seed"], r["arm"]) != (name, seed, arm):
                    raise ValueError("Mismatched job")
                runs.append(r)
        groups = grouped(
            [x for r in runs for x in r["rows"]], Identity(load_molecule(Options(smiles=smiles)))
        )
        floor = groups[0]["energy"]
        window = [g for g in groups if g["energy"] <= floor + 3]
        classes = {i: j for j, g in enumerate(window) for i in g["members"]}
        for r in runs:
            rows = r["rows"]
            valid = [x["energy"] for x in rows if "energy" in x]
            gap = min(valid, default=float("inf")) - floor

            def hits(k):
                return len({classes[x["id"]] for x in rows[:k] if x["id"] in classes})

            yield dict(
                name=name,
                seed=r["seed"],
                arm=r["arm"],
                generated=r["generated"],
                attempted=len(rows),
                failed=len(rows) - len(valid),
                union=len(window),
                top1=hits(1),
                top5=hits(5),
                top10=hits(10),
                recall=hits(10) / len(window),
                gap=gap,
                within05=int(gap <= 0.5),
                gen=r["gen"],
                total=r["total"],
            )


def report(root, panel, seeds, arms, path):
    rows = list(scores(root, panel, seeds, arms))
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for arm in arms:
        subset = [r for r in rows if r["arm"] == arm]
        print(
            arm,
            {
                k: round(fn(r[k] for r in subset), 4)
                for k, fn in dict(
                    attempted=sum,
                    failed=sum,
                    top5=mean,
                    top10=mean,
                    recall=mean,
                    within05=sum,
                    gen=median,
                    total=median,
                ).items()
            },
        )


if __name__ == "__main__":
    report(ROOT / "scored", PANEL, SEEDS, ARMS, "docs/m4-results.csv")
