"""Refine supplied neutral singlet coordination isomers without an organic force field."""

from pathlib import Path
import json
import numpy as np
from rdkit.Chem import GetPeriodicTable
from PyConSolv.ensemble import Options, backends
from PyConSolv.ensemble.workflow import _atomic, _checkpoint, _checksum, _lock
from .coordination import check_complex


def refine(
    output,
    elements,
    poses,
    metal,
    donors,
    geometry,
    *,
    charge,
    multiplicity,
    solvent="gas",
    xtb="xtb",
    timeout=600,
    method="gfn2",
    orca="orca",
):
    """Refine a set of mapped isomers of the same complex, in Å. First pose defines topology."""
    if charge != 0 or multiplicity != 1:
        raise ValueError("Only neutral singlets supported")
    if solvent not in ("gas", "water", "chloroform"):
        raise ValueError("Unsupported solvent")
    if sum(GetPeriodicTable().GetAtomicNumber(e) for e in elements) % 2:
        raise ValueError("Odd electron singlet")
    poses = np.asarray(poses, float)
    if poses.ndim != 3 or not len(poses):
        raise ValueError("Supply at least one pose")

    def check(x):
        check_complex(elements, poses[0], x, metal, donors, geometry)

    for x in poses:
        check(x)
    if method not in ("gfn2", "orca"):
        raise ValueError("Choose gfn2 or orca")
    info = backends.describe(
        method, Options(solvent=solvent, frequencies=True, xtb=xtb, orca=orca), elements
    )
    root = Path(output).resolve()
    signature = dict(
        elements=list(elements),
        geometry=geometry,
        donors=list(donors),
        metal=metal,
        charge=charge,
        multiplicity=multiplicity,
        backend=info,
        timeout=timeout,
        inputs=_checksum(poses.tolist()),
        code=[
            backends.digest(f)
            for f in (__file__, Path(__file__).with_name("coordination.py"), backends.__file__)
        ],
    )
    with _lock(root):
        manifest = root / "manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != signature:
                raise ValueError("Changed inputs")
        elif any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("Use an empty directory")
        _atomic(manifest, signature)
        (root / "records").mkdir(exist_ok=True)
        results = []
        for i, x in enumerate(poses):
            tag = f"complex-{i:06}"

            def calculate():
                import tempfile

                folder = Path(tempfile.mkdtemp(prefix=tag, dir=root))
                try:
                    row = backends.optimize(folder, info, elements, x, timeout)
                    check(row["x"])
                    return dict(row, folder=folder.name)
                except (ValueError, RuntimeError, IndexError) as e:
                    return dict(error=str(e), folder=folder.name)

            results.append(_checkpoint(root, tag, dict(manifest=_checksum(signature)), calculate))
        _atomic(root / "complexes.json", results)
        return results
