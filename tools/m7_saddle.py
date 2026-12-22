"""Small real ORCA regression. Trans HOOH torsional saddle and downhill optimizations."""

from pathlib import Path
import subprocess
import shutil
import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolTransforms import GetDihedralDeg
from PyConSolv.sampling.molecule import System
from PyConSolv.refinement.saddle import read_modes, saddle_guesses
from PyConSolv.ensemble.backends import _read_xyz

system = System(Chem.AddHs(Chem.MolFromSmiles("OO")))
symbols = ["O", "O", "H", "H"]


def calculate(name, x, ts):
    root = Path("runs/m7/peroxide") / name
    root.mkdir(exist_ok=True, parents=True)
    opt = "OptTS Freq\n%geom Calc_Hess true end" if ts else "TightOpt Freq"
    text = f"! r2SCAN-3c TightSCF {opt}\n* xyz 0 1\n"
    text += "".join(e + " " + " ".join(map(str, row)) + "\n" for e, row in zip(symbols, x)) + "*\n"
    inp = root / "job.inp"
    log = root / "output.log"
    if (
        not log.exists()
        or inp.read_text() != text
        or "ORCA TERMINATED NORMALLY" not in log.read_text()
    ):
        inp.write_text(text)
        with log.open("w") as stream:
            subprocess.run(
                [shutil.which("orca"), "job.inp"],
                cwd=root,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=900,
            )
    if "THE OPTIMIZATION HAS CONVERGED" not in log.read_text():
        raise RuntimeError(name)
    x = _read_xyz(root / "job.xyz", symbols)
    # ORCA can report a last optimizer step differing slightly from the frequency geometry.
    rows = (root / "job.hess").read_text().split("$atoms")[1].strip().splitlines()[1:5]
    actual = np.array([row.split()[2:] for row in rows], float) * 0.52917721067
    if np.max(abs((actual - actual.mean(0)) - (x - x.mean(0)))) > 0.001:
        raise ValueError("Optimizer and frequency geometry disagree")
    x = actual
    modes = read_modes(system, x, root / "job.hess", atom_map=system.map)
    angle = GetDihedralDeg(system.at(x).GetConformer(), 2, 0, 1, 3)
    print(name, angle, modes.cart[0], flush=True)
    if not ts and modes.cart[0].min() <= 0:
        raise ValueError("Non-minimum endpoint")
    return modes, angle


if __name__ == "__main__":
    modes, _ = calculate(
        "trans", [[-0.725, 0, 0], [0.725, 0, 0], [-0.89, 0.96, 0], [0.89, -0.96, 0]], True
    )
    direction, guesses = saddle_guesses(modes, 1, 413, rms=0.02)
    again, _ = calculate("repeat", guesses[0], True)
    saddle_guesses(again, 1, 413)
    shift = direction * 0.18 / np.max(np.linalg.norm(direction, axis=1))
    angles = [calculate(f"side{k}", modes.x + k * shift, False)[1] for k in (-1, 1)]
    if not (angles[0] * angles[1] < 0 and all(60 < abs(a) < 150 for a in angles)):
        raise ValueError("Unresolved endpoints")
