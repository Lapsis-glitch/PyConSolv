"""One independent DFT reoptimization of a screened zinc complex."""

import json
from pathlib import Path
from m7_complexes import example
from PyConSolv.refinement.metal import refine

case = example("Zn")
source = json.loads(Path("runs/m7/perturbed-Zn-gas/complexes.json").read_text())
best = min((row for row in source if "energy" in row), key=lambda row: row["energy"])
case["poses"] = [best["x"]]
result = refine("runs/m7/zn-dft", **case, method="orca", timeout=3600)[0]
print(best["id"], result.get("error", result.get("lowest_cm")))
