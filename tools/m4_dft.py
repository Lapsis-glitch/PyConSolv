"""Exploratory DFT energy audit at fixed GFN2 geometries on the M4 panel."""

from concurrent.futures import ProcessPoolExecutor
import csv
import json
import re
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from m4_compare import ARMS, PANEL, ROOT, SEEDS, Identity, Options, grouped, load_molecule
from PyConSolv.ensemble import backends
from PyConSolv.ensemble.workflow import _atomic, _checksum


def single_point(job):
    elements, x, binary, sha = job
    text = "! r2SCAN-3c TightSCF SP\n%maxcore 1000\n* xyz 0 1\n"
    text += "".join(e + " " + " ".join(map(str, row)) + "\n" for e, row in zip(elements, x)) + "*\n"
    path = ROOT / "dft" / (_checksum([text, sha]) + ".json")
    if not path.exists():
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "job.inp").write_text(text)
            result = subprocess.run(
                [binary, "job.inp"],
                cwd=d,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=900,
            )
            log = result.stdout.decode(errors="replace")
            path.with_suffix(".log").write_text(log)
            if (
                result.returncode
                or "ORCA TERMINATED NORMALLY" not in log
                or "SCF CONVERGED" not in log
            ):
                raise RuntimeError(f"Check {path.with_suffix('.log')}")
            energy = (
                float(re.findall(r"FINAL SINGLE POINT ENERGY\s+([-\d.]+)", log)[-1])
                * backends.HARTREE
            )
            if not np.isfinite(energy):
                raise ValueError("Invalid DFT energy")
            _atomic(path, dict(energy=energy, input=text, sha256=sha))
    return json.loads(path.read_text())["energy"]


def audit():
    binary = backends.executable("orca")
    sha = backends.digest(binary)
    (ROOT / "dft").mkdir(exist_ok=True)
    records = []
    with ProcessPoolExecutor(8) as pool:
        for name, smiles in PANEL.items():
            runs = [
                json.loads((ROOT / "scored" / f"{name}-{s}-{a}.json").read_text())
                for s in SEEDS
                for a in ARMS
            ]
            mol = load_molecule(Options(smiles=smiles))
            groups = grouped([x for r in runs for x in r["rows"]], Identity(mol))
            elements = [a.GetSymbol() for a in mol.GetAtoms()]
            print(name, len(groups), flush=True)
            values = list(pool.map(single_point, [(elements, g["x"], binary, sha) for g in groups]))
            membership = {key: i for i, g in enumerate(groups) for key in g["members"]}
            gaps = np.array(values) - min(values)
            size = int((gaps <= 3).sum())
            for r in runs:
                ids = {membership[x["id"]] for x in r["rows"] if x["id"] in membership}
                gap = min((gaps[i] for i in ids), default=float("inf"))
                hits = sum(gaps[i] <= 3 for i in ids)
                records.append(
                    dict(
                        name=name,
                        seed=r["seed"],
                        arm=r["arm"],
                        groups=len(groups),
                        union=size,
                        hits=hits,
                        recall=hits / size,
                        gap=gap,
                        within05=int(gap <= 0.5),
                    )
                )
    with open("docs/m4-dft.csv", "w") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    for a in ARMS:
        subset = [r for r in records if r["arm"] == a]
        print(a, np.mean([r["recall"] for r in subset]), sum(r["within05"] for r in subset))


if __name__ == "__main__":
    audit()
