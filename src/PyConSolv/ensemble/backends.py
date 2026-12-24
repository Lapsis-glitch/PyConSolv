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
# Implicit solvents by their name in ORCA, with the name in xTB.
SOLVENTS = {
    "water": "water",
    "methanol": "methanol",
    "acetonitrile": "acetonitrile",
    "dmso": "dmso",
    "dmf": "dmf",
    "acetone": "acetone",
    "thf": "thf",
    "dichloromethane": "ch2cl2",
    "chloroform": "chcl3",
    "toluene": "toluene",
    "hexane": "hexane",
}
_running = set()  # programs started by this process


class SaddlePoint(ValueError):
    """A converged structure with a nonpositive mode, kept so that the search can leave it."""

    def __init__(self, lowest, x, mode):
        super().__init__(f"Nonpositive vibrational frequency {lowest} cm^-1")
        self.lowest, self.x, self.mode = lowest, x, mode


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
    # Keep symbolic links. A virtual environment's bin/python loses its packages when resolved.
    return os.path.abspath(path)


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
        info["theory"] = "r2SCAN-3c TightSCF TightOpt" + " Freq" * options.dft_frequencies
        info.update(threads=options.dft_cores, frequencies=options.dft_frequencies)
    else:
        binary = options.gxtb if method == "gxtb" else options.xtb
        info["frequencies"] = options.frequencies
    if options.charge:
        if method == "mace":
            raise ValueError("MACE-OFF23 only supports neutral molecules")
        info["charge"] = options.charge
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


def fingerprint(value):
    """Checksum of JSON data."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_xyz(path, elements, x):
    lines = [f"{e} {a:.12f} {b:.12f} {c:.12f}" for e, (a, b, c) in zip(elements, x, strict=True)]
    path.write_text("\n".join([str(len(elements)), "", *lines, ""]))


def single_thread():
    return dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def xtb_command(info):
    """xTB call on input.xyz with method and solvent, to be completed by the kind of job."""
    cmd = [info["executable"], "input.xyz"]
    cmd += ["--gxtb"] if info["method"] == "gxtb" else ["--gfn", "2"]
    if info["solvent"] != "gas":
        cmd += ["--alpb", SOLVENTS[info["solvent"]]]
    if info.get("charge"):
        cmd += ["--chrg", str(info["charge"])]
    return cmd


def read_xyz(path, elements):
    lines = path.read_text().splitlines()
    atoms = [a.split() for a in lines[2:] if a.strip()]
    if int(lines[0]) != len(elements) or [a[0] for a in atoms] != elements:
        raise ValueError("Atom order or count changed")
    return np.array([a[1:4] for a in atoms], dtype=float)


def _is_number(word):
    try:
        float(word)
    except ValueError:
        return False
    return True


def _wavenumbers(path):
    """Wavenumbers in cm^-1: the first number after the mode index and optional symmetry label.

    The columns behind them depend on the xTB version, so do not count from the end of the line.
    """
    rows = [line.split() for line in path.read_text().splitlines()]
    return [
        float(next(w for w in row[1:] if _is_number(w))) for row in rows if row and row[0].isdigit()
    ]


def _lowest_mode(path, atoms):
    """Displacements of the lowest vibration from xTB's Gaussian-style output, or None."""
    if not path.exists():
        return None
    lines = path.read_text(errors="replace").splitlines()
    start = next((i for i, a in enumerate(lines) if a.split()[:2] == ["Atom", "AN"]), None)
    if start is None:
        return None
    mode = np.array([a.split()[2:5] for a in lines[start + 1 : start + 1 + atoms]], dtype=float)
    return mode if mode.shape == (atoms, 3) and np.abs(mode).max() > 0 else None


def launch(cmd, folder, stdout, timeout):
    """Run a program in its own process group, on one thread. Returns its exit code and output."""
    process = subprocess.Popen(
        cmd,
        cwd=folder,
        env=single_thread(),
        stdout=stdout,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    _running.add(process)
    try:
        output, _ = process.communicate(timeout=timeout)
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise
    finally:
        _running.discard(process)
    return process.returncode, output


def stop_all():
    """Kill the running programs, which have their own process groups."""
    for process in list(_running):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def parse(folder, info, elements, log):
    method = info["method"]
    modes = None
    if method == "orca":
        if "THE OPTIMIZATION HAS CONVERGED" not in log or "ORCA TERMINATED NORMALLY" not in log:
            raise ValueError("ORCA convergence or termination failure")
        if info["solvent"] != "gas" and "CPCM Dielectric" not in log:
            raise ValueError("Missing CPCM confirmation")
        x = read_xyz(folder / "job.xyz", elements)
        energy = float(re.findall(r"FINAL SINGLE POINT ENERGY\s+([-\d.]+)", log)[-1]) * HARTREE
        if info.get("frequencies", True):
            modes = [float(f) for f in re.findall(r"^\s*\d+:\s+([-\d.]+) cm\*\*-1", log, re.M)]
    elif method == "mace":
        data = json.loads((folder / "result.json").read_text())
        if data["elements"] != elements or not data["converged"]:
            raise ValueError("MACE convergence or atom order failure")
        energy = data["energy_ev"] * 23.060548
        x = np.asarray(data["x"], dtype=float)
    else:
        if "GEOMETRY OPTIMIZATION CONVERGED" not in log or not re.search(
            r"(?<!ab)normal termination of xtb", log
        ):
            raise ValueError("xTB convergence or termination failure")
        path = folder / "xtbopt.xyz"
        x = read_xyz(path, elements)
        energy = float(path.read_text().splitlines()[1].split()[1]) * HARTREE
        if info["frequencies"]:
            modes = _wavenumbers(folder / "vibspectrum")
    if not np.isfinite(energy) or x.shape != (len(elements), 3) or not np.isfinite(x).all():
        raise ValueError("Nonfinite energy or invalid geometry")
    lowest = None
    if modes is not None:
        if len(modes) != x.size or not np.isfinite(modes).all():
            raise ValueError("Invalid frequency count or value")
        rigid = 5 if np.linalg.matrix_rank(x - x.mean(axis=0), tol=1e-4) < 2 else 6
        lowest = min(sorted(modes, key=abs)[rigid:])
        if lowest <= 0:
            raise SaddlePoint(lowest, x, _lowest_mode(folder / "g98.out", len(elements)))
    return dict(energy=energy, x=x.tolist(), lowest_cm=lowest)


def optimize(folder, info, elements, x, timeout):
    method, solvent = info["method"], info["solvent"]
    write_xyz(folder / "input.xyz", elements, x)
    cmd = [info["executable"]]
    if method == "orca":
        medium = "" if solvent == "gas" else f" CPCM({solvent})"
        coord = "".join((folder / "input.xyz").read_text().splitlines(keepends=True)[2:])
        cores = info.get("threads", 1)
        parallel = f"%pal nprocs {cores} end\n" if cores > 1 else ""
        (folder / "job.inp").write_text(
            f"! {info['theory']}{medium}\n%maxcore 900\n{parallel}"
            f"* xyz {info.get('charge', 0)} 1\n{coord}*\n"
        )
        cmd += ["job.inp"]
    elif method == "mace":
        cmd += [str(Path(__file__).with_name("mace_worker.py")), info["model"]]
    else:
        cmd = xtb_command(info) + ["--ohess" if info["frequencies"] else "--opt", "vtight"]
    log = folder / "output.log"
    (folder / "command.json").write_text(json.dumps(cmd))
    with log.open("wb") as stream:
        code, _ = launch(cmd, folder, stream, timeout)
    if code:
        raise RuntimeError(f"{method} exited {code}. See {log}")
    return parse(folder, info, elements, log.read_text(errors="replace"))
