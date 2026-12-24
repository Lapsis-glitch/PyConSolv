"""M8: run standard CREST and keep its complete ensemble, energies and CPU time.

Earlier panels stored only the first ten CREST structures. Full ensembles are needed to compare
coverage without a promotion cap. Scratch files stay on local disk, results go to
runs/m8/crest-3.1.0/ensembles. Set M8_CREST and M8_CREST_ROOT for another version of CREST.

CREST files a structure as a rotamer when its energy and rotational constants match an earlier one.
Different conformers can match by accident, so crest_rotamers.xyz is kept as well and scored too.
"""

import gzip
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from m8_panel import SMALL, flexible
from PyConSolv.ensemble import Options, backends
from PyConSolv.ensemble.search import load_molecule

ROOT = Path(os.environ.get("M8_CREST_ROOT", "runs/m8/crest-3.1.0/ensembles")).resolve()
CREST = Path(os.environ.get("M8_CREST", "runs/m8/crest-3.1.0/unpacked/crest/crest")).resolve()
BAD_XTB = "5d6740994e7cbf726d565e6cac7eae8b9e23350dc4ce1c6dd302c56a8337b819"


def read_ensemble(path, symbols):
    """Return energies in kcal/mol and coordinates in angstrom, checking the atom order."""
    lines = path.read_text().splitlines()
    n = len(symbols)
    rows = []
    for i in range(0, len(lines) - n - 1, n + 2):
        atoms = [a.split() for a in lines[i + 2 : i + 2 + n]]
        if int(lines[i]) != n or [a[0].capitalize() for a in atoms] != symbols:
            raise ValueError(f"Atom order changed in {path}")
        # CREST 3.0 puts the energy first in the comment, CREST 3.1 writes energy=...
        energy = re.search(r"energy=\s*(-?\d+\.\d+)", lines[i + 1])
        energy = float(energy.group(1) if energy else lines[i + 1].split()[0])
        rows.append(
            dict(
                energy=energy * backends.HARTREE,
                x=np.array([a[1:4] for a in atoms], float).tolist(),
            )
        )
    return rows


def trial(job):
    name, smiles, seed, solvent, timeout = job
    path = ROOT / f"{name}-{seed}-{solvent}.json"
    if path.exists():
        return path.stem, "exists"
    mol = load_molecule(Options(smiles=smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=seed) or AllChem.MMFFOptimizeMolecule(mol, maxIters=2000):
        return path.stem, "no start geometry"
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    cmd = [str(CREST), "input.xyz", "--imtdgc", "--gfn2", "-T", "1"]
    if solvent != "gas":
        cmd += ["--alpb", solvent]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="m8-crest-") as tmp:
        d = Path(tmp)
        Chem.MolToXYZFile(mol, str(d / "input.xyz"))
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.perf_counter()
        with (d / "log").open("wb") as stream:
            try:
                code = subprocess.run(
                    cmd, cwd=d, stdout=stream, stderr=subprocess.STDOUT, env=env, timeout=timeout
                ).returncode
            except subprocess.TimeoutExpired:
                code = f"timeout after {timeout} s"
        wall = time.perf_counter() - start
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        log = (d / "log").read_text(errors="replace")
        shutil.copy(d / "log", path.with_suffix(".log"))
        if code or "CREST terminated normally" not in log:
            return path.stem, f"failed: {code}"
        rows = read_ensemble(d / "crest_conformers.xyz", symbols)
        with (d / "crest_rotamers.xyz").open("rb") as a, gzip.open(ROOT / f"{path.stem}-rotamers.xyz.gz", "wb") as b:
            shutil.copyfileobj(a, b)
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    result = dict(name=name, smiles=smiles, seed=seed, solvent=solvent, cpu=cpu, wall=wall, command=cmd, rows=rows)
    path.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
    path.with_suffix(".tmp").replace(path)
    return path.stem, f"{len(rows)} conformers, {cpu:.0f} s CPU"


if __name__ == "__main__":
    # usage: m8_crest.py small|development|held-out seeds solvents workers
    panel, seeds, solvents, workers = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(","), int(sys.argv[4])
    molecules = SMALL if panel == "small" else flexible()[panel == "held-out"]
    if backends.digest(shutil.which("xtb")) == BAD_XTB:
        raise RuntimeError("Known corrupt XYZ writer. Load the working xTB module.")
    ROOT.mkdir(parents=True, exist_ok=True)
    # Longest molecules first, so the pool does not end on a single slow run.
    order = sorted(molecules, key=lambda k: -len(molecules[k]))
    jobs = [(n, molecules[n], int(s), v, 86400) for s in seeds for v in solvents for n in order]
    with ProcessPoolExecutor(workers) as pool:
        for label, status in pool.map(trial, jobs):
            print(label, status, flush=True)
