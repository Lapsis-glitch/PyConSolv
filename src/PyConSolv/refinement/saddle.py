"""Full-system harmonic analysis. Displacements are guesses for a subsequent TS optimizer."""

from pathlib import Path
import numpy as np
from PyConSolv.interfaces.fftk import parseOrcaHessian, BOHR_TO_ANG
from PyConSolv.sampling.modes import curvature


def read_modes(system, xyz, hess_file, *, atom_map):
    """ORCA or PyConSolv PySCF .hess with unweighted Eh/bohr² and $atoms in bohr."""
    xyz = np.asarray(xyz, float)
    lines = [line.strip() for line in Path(hess_file).read_text().splitlines()]
    if lines.count("$atoms") != 1 or lines.count("$hessian") != 1:
        raise ValueError("Expected one full Hessian and atom block")
    i = lines.index("$atoms") + 1
    n = len(system.mass)
    if i >= len(lines) or int(lines[i]) != n:
        raise ValueError("Full-system atom count mismatch")
    rows = [line.split() for line in lines[i + 1 : i + 1 + n]]
    if len(rows) != n or any(len(row) != 5 for row in rows):
        raise ValueError("Malformed $atoms block")
    if [row[0].capitalize() for row in rows] != [a.GetSymbol() for a in system.mol.GetAtoms()]:
        raise ValueError("Atom order mismatch")
    data = np.array([row[1:] for row in rows], float)
    if not np.allclose(data[:, 0], system.mass, atol=0.05, rtol=0):
        raise ValueError("Mass mismatch")
    if xyz.shape != (n, 3) or not np.allclose(data[:, 1:] * BOHR_TO_ANG, xyz, atol=1e-5, rtol=0):
        raise ValueError("Geometry or unit mismatch")
    return curvature(
        system,
        xyz,
        parseOrcaHessian(hess_file),
        units="Eh/bohr2",
        atom_map=atom_map,
        geometry=xyz,
        source=str(hess_file),
    )


def saddle_guesses(modes, n, seed, *, rms=0.05, tolerance=1e-6):
    """Return unstable direction and random stable-only perturbations, RMS in Å per atom."""
    lam, basis = modes.cart
    if n < 1 or rms <= 0 or tolerance <= 0 or not np.isfinite([rms, tolerance]).all():
        raise ValueError("Invalid sample controls")
    if (lam < -tolerance).sum() != 1 or (lam <= tolerance).sum() != 1 or len(lam) < 2:
        raise ValueError("Require one unstable mode and no unresolved soft modes")
    dx = np.random.default_rng(seed).normal(size=(n, len(lam) - 1)) @ basis[:, 1:].T
    dx *= rms * np.sqrt(len(modes.x)) / np.linalg.norm(dx, axis=1, keepdims=True)
    return basis[:, 0].reshape(-1, 3), modes.x + dx.reshape(n, -1, 3)
