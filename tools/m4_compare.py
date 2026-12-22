"""M4 gas phase, small-organic generator comparison. Run from checkout."""

import json, tempfile, subprocess, time, sys, shutil, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataclasses import replace
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem as A
from PyConSolv.ensemble import Options, run, backends
from PyConSolv.ensemble.search import load_molecule, Organic, grouped
from PyConSolv.ensemble.identity import Identity

ROOT = Path("runs/m4").resolve()
PANEL = dict(
    EG="OCCO",
    ME="COCCO",
    DME="COCCOC",
    BD="OCCCCO",
    amine="NCCCO",
    amide="CC(=O)NCCO",
    phenethyl="OCCc1ccccc1",
    ring="OC1CCCCC1",
)
SEEDS = [1729, 11351, 66899]
ARMS = ["standard", "crest", "pyconsolv", "rdkit", "openconf"]


def generate(arm, mol, smi, seed, d):
    if arm in ("crest", "standard"):
        m = Chem.Mol(mol)
        if (
            A.EmbedMolecule(m, randomSeed=seed) != 0
            or A.MMFFOptimizeMolecule(m, maxIters=2000) != 0
        ):
            raise RuntimeError("Unable to prepare CREST input")
        Chem.MolToXYZFile(m, str(d / "input.xyz"))
        cmd = [
            str(ROOT / "crest/crest"),
            "input.xyz",
            "--quick" if arm == "crest" else "--imtdgc",
            "--gfn2",
            "-T",
            "1",
        ]
        with (d / "log").open("wb") as stream:
            res = subprocess.run(
                cmd,
                cwd=d,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=int(os.getenv("CREST_TIMEOUT", "1800")),
            )
        if (
            res.returncode
            or not (d / "crest_conformers.xyz").exists()
            or "CREST terminated normally" not in (d / "log").read_text(errors="replace")
        ):
            raise RuntimeError((d / "log").read_text(errors="replace")[-500:])
        lines = (d / "crest_conformers.xyz").read_text().splitlines()
        n = m.GetNumAtoms()
        coords = []
        for i in range(0, len(lines), n + 2):
            atoms = [a.split() for a in lines[i + 2 : i + 2 + n]]
            assert [a[0].capitalize() for a in atoms] == [a.GetSymbol() for a in m.GetAtoms()]
            coords.append(np.array([a[1:4] for a in atoms], float))
        return coords
    if arm == "pyconsolv":
        run(d / "run", Options(smiles=smi, attempts=100, seed=seed))
        return [r["x"] for r in json.loads((d / "run/mmff.json").read_text())]
    if arm == "rdkit":
        p = A.ETKDGv3()
        p.randomSeed = seed
        p.numThreads = 1
        p.pruneRmsThresh = -1
        A.EmbedMultipleConfs(mol, 100, p)
        energies = A.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=2000)
        rows = [
            dict(x=c.GetPositions(), energy=e, id=str(i))
            for i, (c, (status, e)) in enumerate(zip(mol.GetConformers(), energies))
            if status == 0
        ]
        return [r["x"] for r in grouped(rows, Identity(mol))]
    from openconf import generate_conformers, preset_config

    cfg = replace(preset_config("ensemble"), random_seed=seed, num_threads=1)
    result = generate_conformers(mol, config=cfg, add_hs=False)
    assert [a.GetSymbol() for a in mol.GetAtoms()] == [a.GetSymbol() for a in result.mol.GetAtoms()]
    return [result.coords(i) for i in range(result.n_conformers)]


def trial(job):
    name, seed, arm = job
    path = ROOT / f"{name}-{seed}-{arm}.json"
    target = ROOT / "scored" / path.name
    if target.exists():
        return
    if not path.exists() and os.environ.get("REPLAY_ONLY"):
        return
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    smi = PANEL[name]
    mol = load_molecule(Options(smiles=smi))
    system = Organic(mol)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        start = time.perf_counter()
        if path.exists():
            old = json.loads(path.read_text())
            poses = [r["input"] for r in old["rows"]]
            generated, gen = old["generated"], old["gen"]
        else:
            try:
                poses = generate(arm, mol, smi, seed, d)
            finally:
                if (d / "log").exists():
                    shutil.copy(d / "log", path.with_suffix(".log"))
            gen = time.perf_counter() - start
            generated = len(poses)
        start = time.perf_counter()
        rows = []
        for i, x in enumerate(poses[:10]):
            folder = d / str(i)
            folder.mkdir()
            r = dict(id=path.stem + "-" + str(i), input=np.asarray(x).tolist())
            try:
                info = dict(
                    method="gfn2", solvent="gas", frequencies=True, executable=shutil.which("xtb")
                )
                out = backends.optimize(folder, info, system.elements, x, 180)
                issue = system.validated(out["x"])
                if issue:
                    raise ValueError(issue)
                r.update(out)
            except (ValueError, RuntimeError, IndexError, subprocess.TimeoutExpired) as exc:
                r["error"] = str(exc)
            rows.append(r)
        total = gen + time.perf_counter() - start
        result = dict(
            name=name, seed=seed, arm=arm, generated=generated, gen=gen, total=total, rows=rows
        )
        target.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
        target.with_suffix(".tmp").replace(target)


if __name__ == "__main__":
    if (
        backends.digest(backends.executable("xtb"))
        == "5d6740994e7cbf726d565e6cac7eae8b9e23350dc4ce1c6dd302c56a8337b819"
    ):
        raise RuntimeError("Known corrupt XYZ writer. Load the working xTB module.")
    (ROOT / "scored").mkdir(exist_ok=True, parents=True)
    jobs = [(n, s, a) for s in SEEDS for n in PANEL for a in sys.argv[1:]]
    with ProcessPoolExecutor(min(16, len(jobs))) as pool:
        for i, _ in enumerate(pool.map(trial, jobs)):
            print(i + 1, flush=True)
