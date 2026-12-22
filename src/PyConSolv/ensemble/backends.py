"""One optimizer call in an isolated job directory. Coordinates Å, energies kcal/mol."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

import numpy as np

HARTREE = 627.509474
SOLVENTS = {"water": "water", "chloroform": "chcl3"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def executable(name):
    path = shutil.which(str(name))
    if not path:
        raise ValueError(
            f"Missing executable {name}. Supply its path or load the appropriate module."
        )
    return str(Path(path).resolve())


def describe(method, options, elements):
    if method not in {"gfn2", "gxtb", "mace", "orca"}:
        raise ValueError(f"Unknown backend {method}")
    solvent = options.solvent
    if solvent != "gas" and method not in {"gfn2", "orca"}:
        raise ValueError(f"{method} only supports gas in this workflow")
    info = {"method": method, "solvent": solvent, "threads": 1}
    if method == "mace":
        # Conservative subset for the MACE-OFF23 model family.
        if set(elements) - set("HCNOSPF") - {"Cl", "Br", "I"}:
            raise ValueError("Unsupported MACE-OFF23 element")
        if not options.mace_model or not Path(options.mace_model).is_file():
            raise ValueError("Provide a trusted local MACE-OFF23 file with --mace-model")
        model = Path(options.mace_model).resolve()
        info.update(model=str(model), model_sha256=digest(model))
        binary = options.mace_python or sys.executable
    elif method == "orca":
        binary = options.orca
        info["theory"] = "r2SCAN-3c TightSCF TightOpt Freq"
    else:
        binary = options.gxtb if method == "gxtb" else options.xtb
        info["frequencies"] = options.frequencies
    info["executable"] = executable(binary)
    info["sha256"] = digest(info["executable"])
    if method in {"gxtb", "gfn2"}:
        helptext = subprocess.run(
            [info["executable"], "--help"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30,
            text=True,
        ).stdout
        if method == "gxtb" and "--gxtb" not in helptext:
            raise ValueError("The chosen xTB build does not advertise --gxtb")
        info["xtbpath"] = os.environ.get("XTBPATH", "")
    return info


def _read_xyz(path, elements):
    lines = path.read_text().splitlines()
    atoms = [a.split() for a in lines[2:] if a.strip()]
    if int(lines[0]) != len(elements) or [a[0] for a in atoms] != elements:
        raise ValueError("Atom order or count changed")
    return np.array([a[1:4] for a in atoms], dtype=float)


def parse(folder, info, elements, log):
    method = info["method"]
    modes = None
    if method == "orca":
        if "THE OPTIMIZATION HAS CONVERGED" not in log or "ORCA TERMINATED NORMALLY" not in log:
            raise ValueError("ORCA convergence or termination failure")
        if info["solvent"] != "gas" and "CPCM Dielectric" not in log:
            raise ValueError("Missing CPCM confirmation")
        x = _read_xyz(folder / "job.xyz", elements)
        energy = float(re.findall(r"FINAL SINGLE POINT ENERGY\s+([-\d.]+)", log)[-1]) * HARTREE
        modes = [float(f) for f in re.findall(r"^\s*\d+:\s+([-\d.]+) cm\*\*-1", log, re.M)]
    elif method == "mace":
        data = json.loads((folder / "result.json").read_text())
        if data["elements"] != elements or not data["converged"]:
            raise ValueError("MACE convergence or atom order failure")
        energy = data["energy_ev"] * 23.060548
        x = np.asarray(data["x"], dtype=float)
    else:
        if "GEOMETRY OPTIMIZATION CONVERGED" not in log or "normal termination of xtb" not in log:
            raise ValueError("xTB convergence or termination failure")
        path = folder / "xtbopt.xyz"
        x = _read_xyz(path, elements)
        energy = float(path.read_text().splitlines()[1].split()[1]) * HARTREE
        if info["frequencies"]:
            modes = [
                float(line.split()[-3])
                for line in (folder / "vibspectrum").read_text().splitlines()
                if line.strip() and line.split()[0].isdigit()
            ]
    if not np.isfinite(energy) or x.shape != (len(elements), 3) or not np.isfinite(x).all():
        raise ValueError("Nonfinite energy or invalid geometry")
    lowest = None
    if modes is not None:
        if len(modes) != x.size or not np.isfinite(modes).all():
            raise ValueError("Invalid frequency count or value")
        rigid = 5 if np.linalg.matrix_rank(x - x.mean(axis=0), tol=1e-4) < 2 else 6
        lowest = min(sorted(modes, key=abs)[rigid:])
        if lowest <= 0:
            raise ValueError(f"Nonpositive vibrational frequency {lowest} cm^-1")
    return dict(energy=energy, x=x.tolist(), lowest_cm=lowest)


def optimize(folder, info, elements, x, timeout):
    method, solvent = info["method"], info["solvent"]
    coord = "".join(
        f"{e} {a:.12f} {b:.12f} {c:.12f}\n" for e, (a, b, c) in zip(elements, x, strict=True)
    )
    (folder / "input.xyz").write_text(f"{len(elements)}\n\n" + coord)
    cmd = [info["executable"]]
    if method == "orca":
        medium = "" if solvent == "gas" else f" CPCM({solvent})"
        (folder / "job.inp").write_text(
            f"! {info['theory']}{medium}\n%maxcore 900\n* xyz 0 1\n{coord}*\n"
        )
        cmd += ["job.inp"]
    elif method == "mace":
        cmd += [str(Path(__file__).with_name("mace_worker.py")), info["model"]]
    else:
        cmd += ["input.xyz"] + (["--gxtb"] if method == "gxtb" else ["--gfn", "2"])
        cmd += ["--ohess" if info["frequencies"] else "--opt", "vtight"]
        if solvent != "gas":
            cmd += ["--alpb", SOLVENTS[solvent]]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    log = folder / "output.log"
    (folder / "command.json").write_text(json.dumps(cmd))
    with log.open("wb") as stream:
        process = subprocess.Popen(
            cmd,
            cwd=folder,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
    if code:
        raise RuntimeError(f"{method} exited {code}. See {log}")
    return parse(folder, info, elements, log.read_text(errors="replace"))
