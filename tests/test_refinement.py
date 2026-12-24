import numpy as np
import pytest
from PyConSolv.refinement.coordination import check_complex
from PyConSolv.refinement.saddle import read_modes, saddle_guesses
from PyConSolv.ensemble.search import Organic, load_molecule
from PyConSolv.ensemble import Options
from PyConSolv.sampling.modes import rigid
from PyConSolv.interfaces.fftk import BOHR_TO_ANG


@pytest.mark.parametrize(
    "symbol,geometry,vectors",
    [
        ("Zn", "tetrahedral", [[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]),
        ("Pd", "square-planar", [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]),
        ("Fe", "octahedral", np.vstack([np.eye(3), -np.eye(3)])),
    ],
)
def test_donors(symbol, geometry, vectors):
    x = np.vstack([[0, 0, 0], np.array(vectors) * 2.1 / np.linalg.norm(vectors[0])])

    def check(y):
        return check_complex(
            [symbol] + ["N"] * len(vectors), x, y, 0, list(range(1, len(x))), geometry
        )

    assert check(x + 5)
    y = x.copy()
    y[[1, 2]] = y[[2, 1]]
    with pytest.raises(ValueError):
        check(y)
    y = x.copy()
    y[1] *= 2
    with pytest.raises(ValueError):
        check(y)


def test_modes(tmp_path):
    s = Organic(load_molecule(Options(smiles="C")))
    x = np.array([[0, 0, 0], [1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]], float) * 0.63
    _, b = rigid(x, s.mass)
    mb = np.repeat(s.mass, 3)[:, None] * b
    h = mb @ np.diag([-1] + [1] * (b.shape[1] - 1)) @ mb.T
    f = tmp_path / "ts.hess"
    with f.open("w") as stream:
        print("$atoms", len(x), sep="\n", file=stream)
        for e, m, pos in zip(s.elements, s.mass, x):
            print(e, m, *(pos / BOHR_TO_ANG), file=stream)
        print("$hessian", len(h), sep="\n", file=stream)
        print(*range(len(h)), file=stream)
        for i, row in enumerate(h):
            print(i, *row, file=stream)
    modes = read_modes(s, x, f, atom_map=s.map)
    direction, guesses = saddle_guesses(modes, 5, 21)
    assert np.allclose(((guesses - x) * direction * s.mass[:, None]).sum((1, 2)), 0)
    assert np.allclose(np.linalg.norm(guesses - x, axis=(1, 2)) / np.sqrt(len(x)), 0.05)
    with pytest.raises(ValueError):
        read_modes(s, x + 0.1, f, atom_map=s.map)
    with pytest.raises(ValueError):
        read_modes(s, x, f, atom_map=s.map[::-1])
    modes.cart[0][0] = 1
    with pytest.raises(ValueError):
        saddle_guesses(modes, 1, 2)


def test_periodic_mbar():
    from PyConSolv.refinement.umbrella import profile

    rng = np.random.default_rng(591)
    centers = np.linspace(-np.pi, np.pi, 12, endpoint=False)
    windows = [rng.normal(c, 0.3, 3000) for c in centers]
    out = profile(windows, centers, 1 / 0.09)
    assert np.max(out["free_energy_kbt"]) < 0.25
    assert np.allclose(out["overlap"].sum(1), 1)
    with pytest.raises(ValueError, match="Disconnected"):
        profile([[0.0] * 100, [3.0] * 100], [0.0, 3.0], 100)
    with pytest.raises(ValueError, match="effective"):
        profile(windows, centers, 1 / 0.09, min_ess=40000)


def test_metal_resume(tmp_path, monkeypatch):
    from PyConSolv.refinement.metal import refine
    from PyConSolv.ensemble import backends

    calls = []

    def optimize(folder, info, elements, x, timeout):
        calls.append(1)
        return dict(x=x.tolist(), energy=2.0, lowest_cm=40.0)

    monkeypatch.setattr(backends, "describe", lambda *a: dict(method="gfn2"))
    monkeypatch.setattr(backends, "optimize", optimize)
    x = np.array([[0, 0, 0], [1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]) * 1.25
    args = (tmp_path, ["Zn"] + ["Cl"] * 4, [x], 0, [1, 2, 3, 4], "tetrahedral")
    a = refine(*args, charge=0, multiplicity=1)
    assert a == refine(*args, charge=0, multiplicity=1)
    assert calls == [1]
    with pytest.raises(ValueError):
        refine(*args, charge=-2, multiplicity=1)
    with pytest.raises(ValueError):
        refine(*args, charge=0, multiplicity=3)


def test_swarm_restart(tmp_path):
    mm = pytest.importorskip("openmm")
    from PyConSolv.refinement.swarm import swarm

    s = mm.System()
    force = mm.NonbondedForce()
    force.setNonbondedMethod(force.CutoffPeriodic)
    force.setCutoffDistance(0.8)
    for _ in range(2):
        s.addParticle(12.0)
        force.addParticle(0.0, 0.3, 0.1)
    s.addForce(force)
    xml = tmp_path / "system.xml"
    xml.write_text(mm.XmlSerializer.serialize(s))
    args = (tmp_path / "run", xml, [[0.2, 0.3, 0.4], [0.9, 0.9, 0.9]], [0])
    opts = dict(release=2, equilibration=2, stride=3, blocks=2, platform="Reference")
    result = swarm(*args, **opts)
    assert result == swarm(*args, **opts)
    assert result[0]["frames"] != result[1]["frames"]
    with pytest.raises(ValueError):
        swarm(*args, **opts, temperature=310.0)


def test_interrupted_packing_is_resumed(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from PyConSolv.refinement import solvate as module

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=2)
    Chem.MolToMolFile(mol, str(tmp_path / "ethanol.sdf"))
    names = "C2 C1 O1 H21 H22 H23 H11 H12 HO1".split()
    args = (tmp_path / "box", tmp_path / "ethanol.sdf", 1, "ETOH", names)
    seen = []

    def stop(output, xml, x, solute, **settings):
        seen.append((xml.read_text(), np.array(x)))
        if len(seen) == 1:
            raise KeyboardInterrupt
        return "done"

    monkeypatch.setattr(module, "swarm", stop)
    with pytest.raises(KeyboardInterrupt):
        module.solvate(*args, box_nm=2.7)
    assert module.solvate(*args, box_nm=2.7) == "done"
    assert seen[0][0] == seen[1][0] and np.array_equal(seen[0][1], seen[1][1])
    with pytest.raises(ValueError, match="Changed"):
        module.solvate(*args, box_nm=2.8)
    # OpenMM leaves gaps between its water tiles, which have to be closed.
    system = module_system(seen[0][0])
    mass = sum(system.getParticleMass(i)._value for i in range(system.getNumParticles()))
    edge = system.getDefaultPeriodicBoxVectors()[0][0]._value
    assert mass * 1.66053907e-3 / edge**3 == pytest.approx(0.997, abs=0.002)
    assert not (tmp_path / "box" / "packing.json").read_text() == ""


def module_system(xml):
    from openmm import XmlSerializer

    return XmlSerializer.deserialize(xml)
