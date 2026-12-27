"""M10: choose more flexible metal complexes for a second comparison with CREST.

This applies the rule of m9_panel.py, which stays as it was, with five differences:

- ROTORS rotatable bonds, as for the organic molecules of M8, instead of 5 to 10 rotatable bonds and ring
  coordinates. The coordinates of chelate rings are often locked: a zinc complex of the development file
  with ten of them and no rotatable bond has two conformers within 3 kcal/mol,
- up to PER_METAL complexes with the same metal instead of one, because the held-out file has only nine
  metals with complexes that fit,
- another random order,
- none of the complexes that the first comparison has drawn,
- the geometry after the optimization with GFN2 in the solvent instead of that of tmQM. CREST refuses an
  input if its own first optimization changes a contact, and recommends to optimize the structure before.

The first COUNT complexes are the panel. RESERVE more follow in the same order. They replace complexes
that CREST refuses, and are not used otherwise. m9_compare.py reads the result.

usage: m10_panel.py FILE COUNT RESERVE OUTPUT      (FILE 1 or 3, OUTPUT is a new directory)
"""

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import m9_panel as first
import numpy as np
from rdkit import RDLogger

from PyConSolv.ensemble import Options, backends
from PyConSolv.ensemble.complexes import Complex

SEED, ROTORS, PER_METAL = 20261226, (7, 12), 3
USED = {"DATWOM", "EGEHII", "EHAKIH", "ESEWUU", "IBAFEY", "LAHYUO", "PAWKOQ", "SAWGAB", "TUXLEE"}


def examine(charge, elements, x):
    """The complex if it fits the rule, otherwise the reason."""
    first.FREEDOM = 0, np.inf
    system = first.examine(charge, elements, x)
    return "rotors" if isinstance(system, Complex) and not ROTORS[0] <= len(system.q) <= ROTORS[1] else system


def relaxed(system, charge, x):
    """Geometry after an optimization with GFN2 in the solvent, or None if the complex does not survive it."""
    options = Options(xyz="-", charge=charge, refine="gfn2", solvent=first.SOLVENT, explore=1)
    info = backends.describe("gfn2", options, system.elements)
    with tempfile.TemporaryDirectory(prefix="m10-panel-") as tmp:
        try:
            end = backends.optimize(Path(tmp), info, system.elements, x, 1800)["x"]
        except (RuntimeError, ValueError, OSError):
            return None
    return None if system.validated(end) else np.asarray(end)


def draw(everything, count, output):
    """Go through the complexes in random order until count of them fit. Returns them and the reasons."""
    reasons, panel, metals = Counter(), [], Counter()
    for k in np.random.default_rng(SEED).permutation(len(everything)):
        code, charge, elements, x = everything[k]
        system = "first comparison" if code in USED else examine(charge, elements, x)
        if isinstance(system, Complex):
            metal = elements[next(iter(system.metals))]
            if metals[metal] == PER_METAL:
                system = "metal"
            else:
                x = relaxed(system, charge, x)
                system = "changes with GFN2" if x is None else examine(charge, elements, x)
        taken = isinstance(system, Complex)
        reasons["taken" if taken else system] += 1
        if not taken:
            continue
        metals[metal] += 1
        first.write_xyz(output / f"{code}.xyz", elements, x, f"tmQM {code} charge {charge}")
        donors = [elements[d] for d in system.metals[next(iter(system.metals))]]
        row = dict(name=code, charge=charge, metal=metal, donors=donors, atoms=len(elements))
        panel.append(dict(row, rotors=len(system.q), rings=system.ring_freedom))
        print(panel[-1], flush=True)
        if len(panel) == count:
            break
    return panel, reasons


if __name__ == "__main__":
    RDLogger.DisableLog("rdApp.*")
    part, count, reserve, folder = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    folder.mkdir(parents=True)
    rows, why = draw(first.entries(part), count + reserve, folder)
    for i, r in enumerate(rows):
        r["reserve"] = i >= count
    (folder / "panel.json").write_text(json.dumps(dict(panel=rows, examined=why), indent=2) + "\n")
    print(dict(why))
