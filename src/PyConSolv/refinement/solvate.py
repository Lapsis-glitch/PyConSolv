"""Pack a fresh TIP3P box around a selected mapped conformer before restrained release."""

import json
from pathlib import Path
import numpy as np
from rdkit import Chem
from PyConSolv.ensemble.workflow import _atomic, _lock
from PyConSolv.ensemble.backends import digest
from .swarm import swarm

DENSITY = 0.997  # g/mL


def _close_gaps(system, topology, x, box_nm):
    """Shrink the box to the density of water, moving whole molecules.

    OpenMM cuts its water tile at the faces of the box. The gaps leave the density up to 11% low.
    """
    mass = sum(system.getParticleMass(i)._value for i in range(system.getNumParticles()))
    edge = min(box_nm, (mass * 1.66053907e-3 / DENSITY) ** (1 / 3))
    for residue in topology.residues():
        atoms = [a.index for a in residue.atoms()]
        x[atoms] += x[atoms].mean(axis=0) * (edge / box_nm - 1)
    system.setDefaultPeriodicBoxVectors(*np.diag([edge] * 3))
    return edge


def solvate(
    output,
    sdf,
    rank,
    residue,
    atom_names,
    *,
    forcefields=("charmm36.xml", "charmm36/water.xml"),
    box_nm=2.8,
    **settings,
):
    """Use a supplied neutral, single-residue force field template. SDF rank starts at 1."""
    from openmm import app, unit, XmlSerializer, Vec3

    if type(rank) != int or rank < 1:
        raise ValueError("SDF rank starts at one")
    poses = Chem.SDMolSupplier(str(sdf), removeHs=False)
    if rank > len(poses) or poses[rank - 1] is None:
        raise ValueError("Missing SDF structure")
    mol = poses[rank - 1]
    if (
        len(Chem.GetMolFrags(mol)) != 1
        or Chem.GetFormalCharge(mol)
        or not mol.GetConformer().Is3D()
        or any(a.GetTotalNumHs() or a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    ):
        raise ValueError("Require one neutral explicit-H closed-shell 3D molecule")
    n = mol.GetNumAtoms()
    if len(atom_names) != n or len(set(atom_names)) != n:
        raise ValueError("Supply unique template atom names in SDF order")
    x = mol.GetConformer().GetPositions() / 10
    x -= x.mean(0)
    if (
        not np.isfinite(x).all()
        or not np.isfinite(box_nm)
        or box_nm < max(2.6, 2 * np.abs(x).max() + 2)
    ):
        raise ValueError("Use a larger cubic box or check coordinates")
    topology = app.Topology()
    res = topology.addResidue(residue, topology.addChain())
    atoms = [
        topology.addAtom(name, app.element.Element.getByAtomicNumber(atom.GetAtomicNum()), res)
        for name, atom in zip(atom_names, mol.GetAtoms())
    ]
    for b in mol.GetBonds():
        topology.addBond(atoms[b.GetBeginAtomIdx()], atoms[b.GetEndAtomIdx()])
    field = app.ForceField(*forcefields)
    modeller = app.Modeller(topology, x * unit.nanometer)
    modeller.addSolvent(
        field,
        model="tip3p",
        boxSize=Vec3(box_nm, box_nm, box_nm) * unit.nanometer,
        neutralize=False,
        residueTemplates={res: residue},
    )
    solute = next(modeller.topology.residues())
    if [a.name for a in solute.atoms()] != list(atom_names):
        raise ValueError("Solute atom order changed")
    system = field.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=1.2 * unit.nanometer,
        switchDistance=1.0 * unit.nanometer,
        constraints=app.HBonds,
        residueTemplates={solute: residue},
    )
    root = Path(output).resolve()
    with _lock(root):
        meta, xml, stored = root / "packing.json", root / "system.xml", root / "positions.npy"
        partial = {".lock", "system.xml", "positions.npy", "box.pdb", "packing.tmp"}
        if not meta.exists() and any(p.name not in partial for p in root.iterdir()):
            raise ValueError("Choose an empty packing directory")
        source = dict(
            sdf=digest(sdf),
            rank=rank,
            residue=residue,
            names=list(atom_names),
            box_nm=box_nm,
            forcefields=[digest(f) if Path(f).is_file() else str(f) for f in forcefields],
        )
        if meta.exists():
            # OpenMM numbers CHARMM atom types differently in each process. Keep the first system.
            if json.loads(meta.read_text()) != source:
                raise ValueError("Changed source or packing")
            x = np.load(stored)
        else:
            x = np.array(modeller.positions.value_in_unit(unit.nanometer))
            edge = _close_gaps(system, modeller.topology, x, box_nm)
            modeller.topology.setUnitCellDimensions(Vec3(edge, edge, edge) * unit.nanometer)
            np.save(stored, x)
            xml.write_text(XmlSerializer.serialize(system))
            with (root / "box.pdb").open("w") as stream:
                app.PDBFile.writeFile(modeller.topology, x * unit.nanometer, stream)
            _atomic(meta, source)  # written last, so that its presence means a complete packing
        return swarm(
            root / "swarm",
            xml,
            x,
            list(range(n)),
            **settings,
        )
