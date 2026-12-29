"""Energies and gradients for the search, one geometry at a time and in atomic units."""

from __future__ import annotations

import ctypes
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from rdkit import Chem

from . import backends

BOHR = 0.529177210903  # angstrom
ACCURACY = 5.0  # SCF convergence of tblite: gradients to 3e-5, a thirtieth of the optimizer's limit
OLDEST = 0, 6, 0  # In tblite 0.4.0, solvation energies are not those of xTB, and most solvents are unknown.


class Crash(RuntimeError):
    """The program was killed or took too long, which says nothing about the structure."""


def engine(method):
    """Name and version of the program that will supply the gradients."""
    if method == "gfn2":
        try:
            from tblite.library import get_version
        except ImportError:
            return "xtb"
        version = tuple(get_version())
        name = "tblite " + ".".join(map(str, version))
        if version < OLDEST:
            raise RuntimeError(
                f"{name} is too old. The implicit solvents of old versions are not those of xTB. Install "
                "tblite 0.6 or newer, or uninstall tblite to use the slower xTB program"
            )
        return name
    return "xtb"


def open_surface(info, elements, timeout):
    if info.get("engine", "xtb").startswith("tblite"):
        return Library(info, elements)
    return Program(info, elements, timeout)


class Library:
    """GFN2-xTB from the tblite library in this process, without start-up time and files.

    An SCF starts from the density of the previous geometry, so open one surface per structure.
    """

    def __init__(self, info, elements):
        table = Chem.GetPeriodicTable()
        self.numbers = np.array([table.GetAtomicNumber(e) for e in elements])
        self.solvent = backends.SOLVENTS.get(info["solvent"])
        self.charge = dict(charge=float(info["charge"])) if info.get("charge") else {}
        self.calculator = self.result = None
        self.evaluations = 0

    def __call__(self, x):
        from tblite.interface import Calculator

        if self.calculator is None:
            self.calculator = Calculator("GFN2-xTB", self.numbers, x, **self.charge)
            self.calculator.set("verbosity", 0)
            self.calculator.set("accuracy", ACCURACY)
            if self.solvent:
                self.calculator.add("alpb-solvation", self.solvent)
        self.calculator.update(positions=x)
        self.evaluations += 1
        self.result = self.calculator.singlepoint(self.result)
        return _finite(self.result.get("energy"), self.result.get("gradient"))


class Program:
    """The same from one xTB process per geometry, for g-xTB and without tblite."""

    def __init__(self, info, elements, timeout):
        self.info, self.elements, self.timeout = info, elements, timeout
        self.evaluations = 0

    def __call__(self, x):
        self.evaluations += 1
        try:
            return self._run(x)
        except Crash:
            return self._run(x)

    def _run(self, x):
        with tempfile.TemporaryDirectory(prefix="pyconsolv-") as folder:
            folder = Path(folder)
            backends.write_xyz(folder / "input.xyz", self.elements, x * BOHR)
            try:
                command = backends.xtb_command(self.info) + ["--grad"]
                code, output = backends.launch(command, folder, subprocess.PIPE, self.timeout)
            except subprocess.TimeoutExpired as error:
                raise Crash(f"xTB took more than {self.timeout} s") from error
            if code < 0 or code > 125:  # a signal, or not started at all
                raise Crash(f"xTB ended with exit code {code}")
            energy = re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)", output.decode(errors="replace"))
            if code or not energy or not (folder / "gradient").exists():
                raise RuntimeError("xTB failed")
            lines = (folder / "gradient").read_text().replace("D", "E").splitlines()
        rows = lines[2 + len(x) : 2 + 2 * len(x)]
        return _finite(float(energy[-1]), np.array([a.split() for a in rows], dtype=float))


def _finite(energy, gradient):
    if not np.isfinite(energy) or not np.isfinite(gradient).all():
        raise RuntimeError("Nonfinite energy or gradient")
    return float(energy), gradient


def limit_threads():
    """Keep the numerical libraries that this process has already loaded to one thread each."""
    paths = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()}
    for path in paths:
        if not re.search(r"(blas|mkl_rt|gomp|iomp)[^/]*\.so", path):
            continue
        library = ctypes.CDLL(path)
        for name in (
            "openblas_set_num_threads",
            "openblas_set_num_threads64_",
            "scipy_openblas_set_num_threads",
            "scipy_openblas_set_num_threads64_",
            "MKL_Set_Num_Threads",
            "omp_set_num_threads",
        ):
            if hasattr(library, name):
                getattr(library, name)(1)
