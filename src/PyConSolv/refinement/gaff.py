"""GAFF2/AM1-BCC parameters for one small molecule, with the atom order of the RDKit molecule kept.

Needs the AmberTools programs antechamber, parmchk2 and tleap.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
from rdkit import Chem

ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}


def _environment():
    env = dict(os.environ, OMP_NUM_THREADS="1")
    if "AMBERHOME" not in env:
        program = shutil.which("antechamber")
        prefix = Path(program).resolve().parents[1] if program else Path(sys.executable).parents[1]
        env["AMBERHOME"] = str(prefix)
    return env


def _call(command, folder, log):
    try:
        done = subprocess.run(
            command,
            cwd=folder,
            env=_environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
    except FileNotFoundError as e:
        raise ValueError(f"Missing AmberTools program {command[0]}") from e
    (folder / log).write_text(done.stdout)
    if done.returncode:
        last = " | ".join(done.stdout.strip().splitlines()[-3:])
        raise RuntimeError(f"{command[0]} failed: {last}")


def _bonds(mol):
    return {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in mol.GetBonds()}


def _contacts(elements, x):
    """Atom pairs within 1.25 times the sum of covalent radii."""
    table = Chem.GetPeriodicTable()
    radii = np.array([table.GetRcovalent(e) for e in elements])
    distance = np.linalg.norm(x[:, None] - x[None], axis=2)
    close = np.triu(distance < 1.25 * (radii[:, None] + radii[None]), 1)
    return {frozenset(map(int, pair)) for pair in zip(*np.nonzero(close))}


def _mol2_atoms(path):
    """Lines of the atom table split into words."""
    table = path.read_text().split("@<TRIPOS>ATOM")[1].split("@<TRIPOS>")[0]
    return [line.split() for line in table.strip().splitlines()]


def _charges(mol, x, folder, residue):
    """AM1-BCC charges at one geometry. antechamber uses fixed file names, so give it a folder."""
    folder.mkdir()
    elements = [a.GetSymbol() for a in mol.GetAtoms()]
    copy = Chem.Mol(mol)
    copy.RemoveAllConformers()
    conformer = Chem.Conformer(len(elements))
    conformer.SetPositions(np.asarray(x, dtype=float))
    copy.AddConformer(conformer)
    with Chem.SDWriter(str(folder / "in.sdf")) as writer:
        writer.write(copy)
    command = "antechamber -i in.sdf -fi sdf -o out.mol2 -fo mol2 -at gaff2 -c bcc -m 1 -s 2 -dr no"
    command = command.split() + ["-nc", str(Chem.GetFormalCharge(mol)), "-rn", residue]
    _call(command, folder, "antechamber.log")
    atoms = _mol2_atoms(folder / "out.mol2")
    names = [re.sub(r"\d+$", "", a[1]).capitalize() for a in atoms]
    moved = np.array([a[2:5] for a in atoms], dtype=float) - copy.GetConformer().GetPositions()
    if names != elements or np.abs(moved).max() > 0.01:
        raise RuntimeError("antechamber changed the atom order")
    lines = (folder / "sqm.pdb").read_text().splitlines()
    optimized = [[line[30:38], line[38:46], line[46:54]] for line in lines if line[:4] == "ATOM"]
    if _contacts(elements, np.array(optimized, dtype=float)) != _bonds(mol):
        raise RuntimeError("The AM1 optimization changed the bonding")
    return np.array([float(a[8]) for a in atoms])


def parametrize(mol, geometries, folder, residue="LIG"):
    """Write solute.prmtop and solute.inpcrd to folder. Returns the largest charge spread in e.

    AM1-BCC charges depend on the conformer, so give several geometries (angstrom). Their charges
    are averaged.
    """
    folder = Path(folder)
    elements = [a.GetSymbol() for a in mol.GetAtoms()]
    if set(elements) - ELEMENTS:  # AmberTools gives silicon carbon parameters without a warning
        raise ValueError(f"GAFF2 does not cover {sorted(set(elements) - ELEMENTS)}")
    folder.mkdir(parents=True)
    charges = np.array(
        [_charges(mol, x, folder / f"charges-{i}", residue) for i, x in enumerate(geometries)]
    )
    mean = charges.mean(axis=0)
    mean += (Chem.GetFormalCharge(mol) - mean.sum()) / len(mean)

    head, rest = (folder / "charges-0" / "out.mol2").read_text().split("@<TRIPOS>ATOM\n")
    atoms, tail = rest.split("@<TRIPOS>BOND", 1)
    lines = [
        line[: line.rindex(line.split()[-1])] + f"{q:.6f}"
        for line, q in zip(atoms.strip("\n").splitlines(), mean, strict=True)
    ]
    text = head + "@<TRIPOS>ATOM\n" + "\n".join(lines) + "\n@<TRIPOS>BOND" + tail
    (folder / "solute.mol2").write_text(text)
    # The default parameter set of parmchk2 is GAFF, which would override GAFF2 terms.
    command = "parmchk2 -i solute.mol2 -f mol2 -o solute.frcmod -s gaff2"
    _call(command.split(), folder, "parmchk2.log")
    if "ATTN" in (folder / "solute.frcmod").read_text():
        raise RuntimeError(f"Missing GAFF2 parameters. See {folder / 'solute.frcmod'}")
    (folder / "leap.in").write_text(
        "source leaprc.gaff2\nloadamberparams solute.frcmod\nmol = loadmol2 solute.mol2\n"
        "saveamberparm mol solute.prmtop solute.inpcrd\nquit\n"
    )
    _call(["tleap", "-f", "leap.in"], folder, "tleap.log")
    if not (folder / "solute.prmtop").exists():
        raise RuntimeError(f"tleap wrote no topology. See {folder / 'tleap.log'}")
    numbers = _section(folder / "solute.prmtop", "ATOMIC_NUMBER")
    bonds = _section(folder / "solute.prmtop", "BONDS_INC_HYDROGEN")
    bonds += _section(folder / "solute.prmtop", "BONDS_WITHOUT_HYDROGEN")
    pairs = {frozenset((i // 3, j // 3)) for i, j in zip(bonds[::3], bonds[1::3])}
    if numbers != [a.GetAtomicNum() for a in mol.GetAtoms()] or pairs != _bonds(mol):
        raise RuntimeError("tleap changed the atom order or the bonding")
    return float(np.ptp(charges, axis=0).max())


def _section(path, name):
    """Integers of one section of an Amber topology."""
    text = path.read_text().split(f"%FLAG {name}", 1)[1].split("%FLAG", 1)[0]
    return [int(v) for line in text.splitlines()[2:] for v in line.split()]
