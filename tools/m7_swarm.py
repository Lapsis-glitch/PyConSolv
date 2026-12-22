"""Short OpenMM installation check with the bundled solvated villin fixture."""

from pathlib import Path
import openmm as mm
from openmm import app, unit
from PyConSolv.refinement.swarm import swarm

root = Path("runs/m7/villin")
root.mkdir(parents=True, exist_ok=True)
pdb = app.PDBFile(str(Path(app.__file__).parent / "data/test.pdb"))
field = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
system = field.createSystem(
    pdb.topology,
    nonbondedMethod=app.PME,
    nonbondedCutoff=1 * unit.nanometer,
    constraints=app.HBonds,
)
solute = [
    a.index for a in pdb.topology.atoms() if a.residue.name not in ("HOH", "Cl", "CL", "Na", "NA")
]
xml = root / "system.xml"
xml.write_text(mm.XmlSerializer.serialize(system))
for row in swarm(
    root / "box",
    xml,
    pdb.positions.value_in_unit(unit.nanometer),
    solute,
    release=10,
    equilibration=20,
    stride=20,
    blocks=3,
):
    print(row["seed"], [round(frame["potential_kj_mol"], 2) for frame in row["frames"]])
