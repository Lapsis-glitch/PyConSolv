"""Executed by a separate MACE environment, never imported by the core package."""

import json
from pathlib import Path
import sys


def main():
    import ase
    from ase.io import read
    from ase.optimize import BFGS
    import mace
    from mace.calculators import MACECalculator
    import torch

    atoms = read("input.xyz")
    atoms.calc = MACECalculator(model_paths=sys.argv[1], device="cpu", default_dtype="float64")
    supported = {int(z) for z in atoms.calc.models[0].atomic_numbers}
    if set(atoms.get_atomic_numbers()) - supported:
        raise ValueError("Unsupported elements in loaded MACE model")
    converged = BFGS(atoms).run(fmax=0.003, steps=400)
    result = dict(
        x=atoms.positions.tolist(),
        elements=atoms.get_chemical_symbols(),
        converged=bool(converged),
        energy_ev=float(atoms.get_potential_energy()),
        torch=torch.__version__,
        ase=ase.__version__,
        mace=getattr(mace, "__version__", "unknown"),
    )
    Path("result.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
