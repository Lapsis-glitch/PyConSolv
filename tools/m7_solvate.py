"""From generated ethanol in ALPB to a newly packed CHARMM36/TIP3P periodic system."""

from pathlib import Path
from PyConSolv.ensemble import run, Options
from PyConSolv.refinement.solvate import solvate

root = Path("runs/m7/ethanol")
run(
    root / "search",
    Options(smiles="CCO", attempts=50, refine="gfn2", solvent="water", frequencies=True),
)
for i in [1, 2]:
    rows = solvate(
        root / f"rank-{i}",
        root / "search/gfn2.sdf",
        i,
        "ETOH",
        ["C2", "C1", "O1", "H21", "H22", "H23", "H11", "H12", "HO1"],
        release=20,
        equilibration=100,
        blocks=4,
        stride=50,
        seed=921 + 10 * i,
    )
    print(i, [r["production_ps"] for r in rows], flush=True)
