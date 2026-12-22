"""Pack a fresh TIP3P box around a selected mapped conformer before restrained release."""

from pathlib import Path
import numpy as np
from rdkit import Chem
from PyConSolv.ensemble.workflow import _atomic, _lock
from PyConSolv.ensemble.backends import digest
from .swarm import swarm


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
        import json

        meta = root / "packing.json"
        xml = root / "system.xml"
        if not meta.exists() and any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("Choose an empty packing directory")

        source = dict(
            sdf=digest(sdf), rank=rank, residue=residue, names=list(atom_names), box_nm=box_nm
        )
        if meta.exists() and json.loads(meta.read_text()) != source:
            raise ValueError("Changed source or packing")
        content = XmlSerializer.serialize(system)
        if xml.exists() and xml.read_text() != content:
            raise ValueError("System changed")
        _atomic(meta, source)
        xml.write_text(content)
        with (root / "box.pdb").open("w") as stream:
            app.PDBFile.writeFile(modeller.topology, modeller.positions, stream)
        return swarm(
            root / "swarm",
            xml,
            modeller.positions.value_in_unit(unit.nanometer),
            list(range(n)),
            **settings,
        )
