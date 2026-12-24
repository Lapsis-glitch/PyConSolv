"""M9: choose metal complexes from the public tmQM data set by a fixed random rule.

tmQM (Balcells and Skjelstad, https://github.com/uiocompcat/tmQM, MIT licence) holds complexes from
the Cambridge Structural Database with GFN2-xTB geometries. Development complexes come from its first
file and held-out ones from the third. The second was read during development, for the distances
between metals and halogen atoms and for a list of alkylidenes, so it is not used. Going through a file
in random order, a complex is taken if

- the search accepts it: no ligand bound through neighbouring atoms, one closed-shell complex,
- it has ATOMS atoms and FREEDOM rotatable bonds and ring coordinates together,
- no complex with the same metal is in the panel yet,
- GFN2 with implicit solvent keeps its bonds and its coordination sphere.

usage: m9_panel.py FILE COUNT OUTPUT      (FILE 1 or 3, OUTPUT is a new directory)
"""

import gzip
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from rdkit import RDLogger

from PyConSolv.ensemble import Options, backends
from PyConSolv.ensemble.complexes import Complex, ComplexIdentity, perceive

DATA = Path("runs/m9/tmqm")
SHA256 = {
    1: "4d19dde85d92496b6da47bffe8ca44b4b6f42ac67f47ac42342352d14c6f5e1c",
    3: "975c1772bcea10b87059a63da431f8b7a232c16b77590863703a3c3108b8019d",
}
SEED, SOLVENT = 59083, "dichloromethane"
ATOMS, FREEDOM = (30, 70), (5, 10)


def entries(part):
    """Code, charge, elements and coordinates of all complexes in one file."""
    path = DATA / f"tmQM_X{part}.xyz.gz"
    if backends.digest(path) != SHA256[part]:
        raise RuntimeError(f"{path} is another version of tmQM")
    lines = gzip.decompress(path.read_bytes()).decode().splitlines()
    i, out = 0, []
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i])
        head = dict(re.findall(r"(CSD_code|q|S) = (\S+)", lines[i + 1]))
        rows = [line.split() for line in lines[i + 2 : i + 2 + n]]
        if int(head["S"]) == 0:
            x = np.array([r[1:4] for r in rows], float)
            out.append((head["CSD_code"], int(head["q"]), [r[0] for r in rows], x))
        i += n + 2
    return out


def examine(charge, elements, x):
    """The complex if it fits the rule, otherwise the reason."""
    if not ATOMS[0] <= len(elements) <= ATOMS[1]:
        return "size"
    try:
        system = Complex(perceive(elements, x, charge))
        ComplexIdentity(system)
    except (ValueError, RuntimeError) as error:
        return str(error).split(",")[0].split(":")[0]
    if system.validated(x):
        return "input"
    if not FREEDOM[0] <= len(system.q) + system.ring_freedom <= FREEDOM[1]:
        return "freedom"
    return system


def kept(system, charge, x):
    """Does the complex survive an optimization with GFN2 in the solvent?"""
    options = Options(xyz="-", charge=charge, refine="gfn2", solvent=SOLVENT, explore=1)
    info = backends.describe("gfn2", options, system.elements)
    with tempfile.TemporaryDirectory(prefix="m9-panel-") as tmp:
        try:
            result = backends.optimize(Path(tmp), info, system.elements, x, 1800)
        except (RuntimeError, ValueError, OSError):
            return False
    return not system.validated(result["x"])


def write_xyz(path, elements, x, comment):
    rows = [f"{e:2s} {a:14.8f} {b:14.8f} {c:14.8f}" for e, (a, b, c) in zip(elements, x, strict=True)]
    Path(path).write_text("\n".join([str(len(rows)), comment, *rows]) + "\n")


if __name__ == "__main__":
    RDLogger.DisableLog("rdApp.*")
    part, count, output = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    output.mkdir(parents=True)
    everything, reasons, panel, metals = entries(part), {}, [], set()
    for k in np.random.default_rng(SEED).permutation(len(everything)):
        code, charge, elements, x = everything[k]
        system = examine(charge, elements, x)
        if isinstance(system, Complex):
            metal = elements[next(iter(system.metals))]
            if metal in metals:
                system = "metal"
            elif not kept(system, charge, x):
                system = "changes with GFN2"
        reason = "taken" if isinstance(system, Complex) else system
        reasons[reason] = reasons.get(reason, 0) + 1
        if reason != "taken":
            continue
        metals.add(metal)
        write_xyz(output / f"{code}.xyz", elements, x, f"tmQM {code} charge {charge}")
        row = dict(name=code, charge=charge, metal=metal, donors=[elements[d] for d in system.metals[next(iter(system.metals))]])
        row.update(atoms=len(elements), rotors=len(system.q), rings=system.ring_freedom)
        panel.append(row)
        print(row, flush=True)
        if len(panel) == count:
            break
    (output / "panel.json").write_text(json.dumps(dict(panel=panel, examined=reasons), indent=2) + "\n")
    print(reasons)
