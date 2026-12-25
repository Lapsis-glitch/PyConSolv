"""Conformer populations in explicit solvent."""

import json
from pathlib import Path
import shutil
import subprocess
import tracemalloc

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from PyConSolv.ensemble import Options, explore
from PyConSolv.ensemble.identity import Identity
from PyConSolv.ensemble.search import Organic, load_molecule
from PyConSolv.refinement import explicit, gaff, quench

FILES = Path(__file__).parent / "Testfiles" / "explicit"


def setup(smiles):
    mol = load_molecule(Options(smiles=smiles))
    system = Organic(mol)
    AllChem.EmbedMolecule(mol, randomSeed=4)
    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    return system, Identity(mol, merge_mirrors=True), mol.GetConformer().GetPositions()


def fitted(a, b):
    """Root-mean-square distance after the best rotation."""
    a, b = a - a.mean(0), b - b.mean(0)
    u, s, v = np.linalg.svd(a.T @ b)
    s[-1] *= np.sign(np.linalg.det(u @ v))
    return np.sqrt(max((a**2).sum() + (b**2).sum() - 2 * s.sum(), 0) / len(a))


def turned(system, x, degrees):
    return system.rotate(x, np.radians(degrees) - system.angles(x))


def test_wells_are_symmetric_and_ignore_shallow_dips():
    rng = np.random.default_rng(1)

    def normal(centre, width, n):
        return np.radians(rng.normal(centre, width, n))

    three = np.concatenate([normal(65, 12, 30000), normal(180, 14, 40000)])
    three = np.concatenate([three, -three])
    basins = lambda angles: explicit.basins(explicit.histogram(angles))
    assert np.degrees(basins(three)) == pytest.approx([-120, 0, 120], abs=4)
    assert len(basins(normal(180, 20, 10000))) == 0
    assert len(basins(rng.uniform(-np.pi, np.pi, 100000))) == 0
    rare = np.concatenate([normal(65, 12, 99700), normal(180, 12, 300)])
    assert len(basins(rare)) == 0


def test_states_merge_symmetry_and_reflection():
    system, identity, x = setup("CCCCC")
    states = explicit.States(system, identity)
    assert len(states.quartets) == 2
    wells = [(a, b) for a in (60, 180, -60) for b in (60, 180, -60)]
    states.fit(np.array([turned(system, x, w) for w in wells]))
    keys = [tuple(states.assign(turned(system, x, w)[None])[0][0]) for w in wells]
    label = dict(zip(wells, keys))
    # Reversal of the chain and reflection leave four conformers of pentane.
    assert len(set(keys)) == 4
    assert label[180, 60] == label[60, 180] == label[-60, 180] == label[180, -60]
    assert label[60, 60] == label[-60, -60] != label[60, -60] == label[-60, 60]


def test_coordinates_cover_rings_and_leave_out_hydrogen():
    system, *_ = setup("OCCO")
    assert len(system.q) == 3 and len(explicit.coordinates(system)) == 1
    system, *_ = setup("OC1CCCCC1")
    assert len(explicit.coordinates(system)) == 7  # six ring torsions and the handedness of C1
    system, *_ = setup("OCc1ccccc1")
    assert len(explicit.coordinates(system)) == 1
    system, *_ = setup("Nc1ccccc1CO")
    assert system.invertible and len(explicit.coordinates(system)) == 1
    system, *_ = setup("C[C@@H]1COc2ccccc2O1")  # a partly conjugated ring also has two forms
    assert len(explicit.coordinates(system)) == 3


@pytest.mark.parametrize("smiles, number", [("OC1CCCCC1", 5), ("OCC(O)CO", 6)])
def test_exchange_of_equal_branches_does_not_merge_conformers(smiles, number):
    mol = load_molecule(Options(smiles=smiles))
    system, identity = Organic(mol), Identity(mol, merge_mirrors=True)
    AllChem.EmbedMultipleConfs(mol, 200, randomSeed=7)
    AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
    x = np.array([c.GetPositions() for c in mol.GetConformers()])
    keys = [tuple(k) for k in explicit.States(system, identity).fit(x).assign(x)[0].tolist()]
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    skeleton = Chem.RemoveHs(mol)
    maps = [list(m) for m in skeleton.GetSubstructMatches(skeleton, uniquify=False)]

    def distance(a, b):
        """Heavy-atom distance over all symmetric numberings and mirror images."""
        a, b = a[heavy], b[heavy]
        return min(fitted(a * [1, 1, sign], b[m]) for m in maps for sign in (1, -1))

    first = {}
    for key, y in zip(keys, x):
        assert distance(first.setdefault(key, y), y) < 0.3
    assert len(first) == number


def test_populations_errors_and_matching():
    system, identity, x = setup("CCCC")
    trans, gauche = turned(system, x, [180]), turned(system, x, [65])
    rng = np.random.default_rng(2)
    data = np.empty((2, 500, 3, *x.shape))
    share = np.array([0.7, 0.5])  # of the trans form in the two groups
    for g in range(2):
        for index in np.ndindex(500, 3):
            data[g][index] = trans if rng.random() < share[g] else gauche
            if rng.random() < 0.5:
                data[g][index] *= [1, 1, -1]
    known = [dict(id="a", energy=0.0, x=trans), dict(id="b", energy=0.5, x=trans + 1.0)]
    result = explicit.analyse(system, identity, data, known)
    first, second = result["states"]
    assert first["population"] == pytest.approx(0.6, abs=0.03)
    assert first["population"] + second["population"] == pytest.approx(1)
    assert first["groups"] == pytest.approx(share, abs=0.05)
    assert result["largest_group_difference"] == pytest.approx(0.2, abs=0.08)
    assert result["group_distance"] == pytest.approx(result["largest_group_difference"])
    [torsion] = result["torsions"]  # the two gauche forms are mirror images
    assert result["largest_torsion_difference"] == pytest.approx(result["largest_group_difference"], abs=1e-4)
    assert sorted(torsion["shares"]) == pytest.approx([second["population"], first["population"]], abs=1e-4)
    assert sorted(np.abs(torsion["degrees"])) == pytest.approx([65, 180], abs=1)
    assert first["error"] == pytest.approx(0.1, abs=0.03)  # half the difference of the groups
    assert np.mean(first["blocks"]) == pytest.approx(first["population"], abs=1e-5)
    assert first["conformers"] == ["a", "b"] and second["conformers"] == []
    assert result["covered"] == first["population"]
    assert abs(abs(second["torsions"][0]) - 65) < 1


def test_torsions_converge_before_their_combinations():
    system, identity, x = setup("OCCCCCCCl")
    rng = np.random.default_rng(4)
    wells = rng.choice([180, 65, -65], p=[0.6, 0.2, 0.2], size=(3 * 400, len(system.q)))
    data = np.array([turned(system, x, w) for w in wells]).reshape(3, 200, 2, *x.shape)
    result = explicit.analyse(system, identity, data)
    assert len(result["torsions"]) == 5 and len(result["states"]) > 100  # without the hydrogen atom
    assert result["largest_torsion_difference"] < 0.08 < 0.2 < result["group_distance"]
    assert [s["x"] is None for s in result["states"]] == [s["population"] < explicit.RARE for s in result["states"]]
    for row in result["torsions"]:
        assert sum(row["shares"]) == pytest.approx(1, abs=1e-3)
        assert np.mean(row["groups"], axis=0) == pytest.approx(row["shares"], abs=1e-3)
        assert set(np.abs(row["degrees"]).round()) <= {65, 180}


def test_unseen_conformers_are_reported():
    system, identity, x = setup("CCCC")
    data = np.broadcast_to(turned(system, x, [180]), (1, 50, 3, *x.shape))
    trans, gauche = turned(system, x, [180]), turned(system, x, [65])
    # Both wells must occur for the boundary, so mix in a few frames of the other one.
    data = np.array(data)
    data[0, 20] = gauche
    result = explicit.analyse(
        system, identity, data, [dict(id="t", energy=0, x=trans), dict(id="g", energy=0, x=gauche)]
    )
    assert result["largest_group_difference"] is None
    assert result["covered"] == pytest.approx(1)
    assert result["states"][1]["implicit_weight"] == pytest.approx(2 / 3)  # two mirror images


def test_conformers_in_empty_wells_get_no_population(tmp_path):
    system, identity, x = setup("CCCC")
    rng = np.random.default_rng(3)
    trans, gauche = turned(system, x, [180]), turned(system, x, [65])
    known = [dict(id="g", energy=0.0, x=gauche), dict(id="t", energy=1.0, x=trans)]
    for rare, seen in ((0.0, False), (0.003, False), (0.02, True)):
        data = np.where(rng.random((1, 4000, 3, 1, 1)) < rare, gauche, trans)
        result = explicit.analyse(system, identity, data, known)
        assert result["states"][0]["conformers"] == ["t"]
        assert result["unseen"] == ([] if seen else ["g"])
        assert result["covered"] > (0.999 if seen or not rare else 0.99)


@pytest.mark.parametrize("smiles", ["C/C=C/CO", "C/C=C\\CO", "C[C@H](O)CC", "C[C@@H](F)[C@H](C)O"])
def test_changed_configuration_is_an_error(smiles):
    system, identity, x = setup(smiles)
    assert not system.validated(x)
    good = np.broadcast_to(x, (1, 50, 3, *x.shape))
    known = [dict(id="a", energy=0.0, x=x)]
    assert explicit.analyse(system, identity, good, known)["covered"] == 1
    bad = np.array(good)
    bad[0, 30, 1] = system.flip(x, system.ez[0][0]) if system.ez else x * [1, 1, -1]
    with pytest.raises(RuntimeError, match="configuration"):
        explicit.analyse(system, identity, bad, known)


def two_forms(system, x, share, groups=1, seed=5):
    """Frames of butane, a given share of them trans, with thermal noise."""
    rng = np.random.default_rng(seed)
    trans, gauche = turned(system, x, [180]), turned(system, x, [70])
    data = np.where(rng.random((groups, 200, 3, 1, 1)) < share, trans, gauche)
    return trans, gauche, data + rng.normal(0, 0.03, data.shape)


def test_unknown_conformers_get_a_clean_geometry(tmp_path):
    system, identity, x = setup("CCCC")
    trans, _, data = two_forms(system, x, 0.6)
    known = [dict(id="t", energy=0.0, x=trans)]
    result = explicit.analyse(system, identity, data, known)
    rows = explicit.typical(system, result["states"], known)
    explicit.write(tmp_path / "out.sdf", system, rows, "water")
    first, second = Chem.SDMolSupplier(str(tmp_path / "out.sdf"), removeHs=False)
    assert first.GetProp("_Name") == "t" and first.GetProp("geometry") == "search"
    assert second.GetProp("geometry") == "simulation"
    y = second.GetConformer().GetPositions()
    lengths = [np.linalg.norm(y[i] - y[j]) for i, j, _ in system.bonds]
    ideal = [np.linalg.norm(x[i] - x[j]) for i, j, _ in system.bonds]
    assert np.abs(np.subtract(lengths, ideal)).max() < 0.015
    assert abs(abs(np.degrees(system.angles(y))[0]) - 70) < 12
    assert float(second.GetProp("population")) == pytest.approx(0.4, abs=0.08)


def force_field_minimum(job):
    """Stands in for GFN2. The torsion wells of the force field are close to those of the frames."""
    system = explore._worker["system"]
    result = system.relax(np.asarray(job[0]), 2000)
    return dict(energy=result.energy, x=result.x.tolist(), evaluations=1)


@pytest.fixture
def surface(monkeypatch):
    first = dict(energy=0.0, gradient=[], gain=0.0)
    monkeypatch.setattr(explore, "_energy", lambda x: first)
    monkeypatch.setattr(explore, "_relax", force_field_minimum)
    return monkeypatch


def relaxed(system, x):
    result = system.relax(x, 5000)
    return dict(energy=result.energy, x=result.x)


def test_heavy_rule_ignores_polar_hydrogen_only():
    system, identity, x = setup("OCCCO")
    rule = quench.heavy_rule(identity, system.heavy)
    turns = [bool(system.heavy[q[3]]) for q in system.q]
    assert sorted(turns) == [False, False, True, True]
    straight = np.full(len(turns), 180.0)
    x = turned(system, x, straight)
    for i, heavy in enumerate(turns):
        y = turned(system, x, straight - 120 * np.eye(len(turns))[i])
        assert not identity.equivalent(x, y)
        assert rule.equivalent(x, y) != heavy
    # Exchanged ends and mirror images still count as the same conformer.
    order, sign = next((o, s) for o, s in identity.orders(system.identity_atoms) if o[0] != 0)
    assert rule.equivalent(y, sign * y[order]) and rule.equivalent(y, -y)
    assert identity._keep != rule._keep  # the original is unchanged
    amine = setup("CCN(C)CCO")
    assert len(quench.heavy_rule(amine[1], amine[0].heavy)._pyramids) == 1


def test_sample_is_regular_and_keeps_the_blocks():
    x = np.zeros((3, 103, 2, 1, 3))
    x[..., 0, 0] = np.arange(3)[:, None, None]
    x[..., 0, 1] = np.arange(103)[None, :, None]
    x[..., 0, 2] = np.arange(2)
    some = quench.sample(x, count=120, discard=0.2, blocks=5)
    assert some.shape == (15, 8, 1, 3)
    assert (some[:, :, 0, 0] == np.repeat(np.arange(3), 5)[:, None]).all()
    assert some[0, :, 0, 1].tolist() == [20, 22, 24, 26, 28, 30, 32, 34]  # blocks of 16 frames
    assert some[4, :, 0, 1].min() == 84 and some[0, :, 0, 2].tolist() == [0, 1] * 4
    every = quench.sample(x, count=10**6)  # not more than there are, and each one once
    assert every.shape == (15, 32, 1, 3) and len(np.unique(every.reshape(-1, 3), axis=0)) == 480


GFN2 = dict(info=dict(method="gfn2"), workers=2, timeout=60)


def test_frames_are_counted_on_the_surface_of_the_search(surface):
    surface.setattr(quench, "BATCH", 300)
    system, identity, x = setup("CCCC")
    trans, gauche, data = two_forms(system, x, 0.6, groups=3)
    known = [dict(relaxed(system, trans), id="t"), dict(relaxed(system, trans + 1), id="same")]
    result = quench.quench(system, identity, data, known, GFN2)
    first, second = result["conformers"]
    # The first of the batches is enough. It has every 33rd of the 1440 frames.
    assert result["frames"] == 45 and result["failed"] == 0 and result["unseen"] == []
    assert result["evaluations"] == 2 * 45  # one for the energy and one from the optimizer
    assert first["id"] == "t" and first["conformers"] == ["t", "same"]
    assert first["population"] == pytest.approx(0.6, abs=0.08)
    assert np.mean(first["groups"]) == pytest.approx(first["population"])
    assert 0.01 < first["error"] < 0.08
    assert first["population"] + second["population"] == pytest.approx(1)
    assert result["covered"] == first["population"] and first["relative_kcal_mol"] < 1e-3
    # The new conformer is a minimum with its own energy.
    end = relaxed(system, gauche)
    gap = end["energy"] - known[0]["energy"]
    assert second["conformers"] == [] and second["id"] == "explicit-000002"
    assert second["relative_kcal_mol"] == pytest.approx(gap, abs=0.01)
    assert identity.equivalent(np.array(second["x"]), end["x"])
    both = known[:1] + [dict(end, id="g")]
    result = quench.quench(system, identity, data, both, GFN2)
    assert result["covered"] == pytest.approx(1)
    assert result["conformers"][1]["implicit_weight"] > 0.1


def test_frames_that_cannot_be_optimized_are_left_out(surface):
    system, identity, x = setup("CCCC")
    trans, gauche, data = two_forms(system, x, 0.5)
    known = [dict(id="t", energy=0.0, x=trans), dict(id="far", energy=1.0, x=gauche)]

    def only_trans(job):
        bent = abs(np.degrees(explore._worker["system"].angles(np.asarray(job[0])))[0]) < 120
        return dict(evaluations=3) if bent else force_field_minimum(job)

    surface.setattr(explore, "_relax", only_trans)
    result = quench.quench(system, identity, data, known, GFN2)
    assert 25 < result["failed"] < 75 and result["frames"] == 100
    assert [r["id"] for r in result["conformers"]] == ["t"] and result["covered"] == 1
    assert result["unseen"] == ["far"] and 0 < result["unseen_weight"] < 1
    surface.setattr(explore, "_energy", lambda x: dict(crash="killed"))
    with pytest.raises(RuntimeError, match="No frame"):
        quench.quench(system, identity, data, known, GFN2)


def test_batches_go_on_while_conformers_are_missing(monkeypatch):
    system, identity, x = setup("CCCCC")
    tt, tg, gg = (turned(system, x, a) for a in ([180, 180], [180, 65], [65, 65]))
    search = quench.Conformers(identity)
    search.add(0.0, tt)
    census = quench.Census(search)
    census.add([dict(energy=e, x=y, evaluations=5) for e, y in ((0, tt), (1, tg), (2, gg), (3, gg))])
    assert census.label == [0, 1, 2, 2] and census.known == [[0], [], []]
    assert census.missing() == 1 / 4  # tg, as gg occurred twice and tt is known
    census.add([dict(energy=0.5, x=tg, evaluations=5), dict(evaluations=7)])
    assert census.label == [0, 1, 2, 2, 1, -1] and census.missing() == 0
    assert census.lowest[1][0] == 0.5 and census.evaluations == 32

    batches = []

    def minima(system, geometries, info):
        rare = [tg, gg] if len(batches) == 0 else []
        batches.append(geometries)
        return [dict(energy=0.0, x=y, evaluations=1) for y in rare + [tt] * (30 - len(rare))]

    monkeypatch.setattr(quench, "minima", minima)
    monkeypatch.setattr(quench, "BATCH", 30)
    monkeypatch.setattr(quench, "MOST", 90)
    data = np.zeros((3, 100, 3, *x.shape)) + np.arange(100)[:, None, None, None]
    census, block = quench.survey(system, search, data, dict(info={}))
    # Two of 30 frames are more than 5%, two of 60 are not.
    assert len(batches) == 2 and census.missing() == 2 / 60
    assert block.tolist() == 2 * np.repeat(np.arange(15), 2).tolist()
    times = [b[:2, 0, 0].tolist() for b in batches]
    assert times == [[20, 28], [22, 30]]  # 16 frames in a block, six of them used


def test_result_adds_what_the_search_did_not_have(surface, tmp_path):
    system, identity, x = setup("CCCC")
    trans, _, data = two_forms(system, x, 0.6, groups=3)
    known = [dict(relaxed(system, trans), id="search-1")]
    mixing = dict(round_trips=500, closest_copies=9.0, nanoseconds=1.0, acceptance=[])
    surface.setattr(explicit, "simulate", lambda *a, **k: None)
    surface.setattr(explicit, "load", lambda folder: (data, mixing))
    config = dict(workers=2, timeout=60)
    manifest = dict(stages=[dict(method="gfn2"), dict(method="orca")], config=config)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    args = dict(solvent="water", nanoseconds=1.0)
    summary = explicit.weigh(tmp_path, system, identity, known, **args)
    assert summary["distinct"] == 2 and summary["covered"] == pytest.approx(0.6, abs=0.05)
    assert "2 conformers above 1%, " in summary["text"] and "already known" in summary["text"]
    first, second = Chem.SDMolSupplier(str(tmp_path / "explicit.sdf"), removeHs=False)
    assert first.GetProp("_Name") == "search-1" and first.GetProp("geometry") == "search"
    assert second.GetProp("geometry") == "simulation"
    assert 0.3 < float(second.GetProp("relative_kcal_mol")) < 1.5
    stored = json.loads((tmp_path / "explicit.json").read_text())
    assert stored["frames"] == 300 and stored["missing"] == 0  # the first of five batches
    assert len(stored["states"]) == 2 and len(stored["conformers"]) == 2
    # Without GFN2, no frames are optimized. Then the torsion wells of the simulation decide.
    manifest["stages"] = [dict(method="orca")]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    summary = explicit.weigh(tmp_path, system, identity, known, **args)
    stored = json.loads((tmp_path / "explicit.json").read_text())
    assert summary["distinct"] == 2 and "conformers" not in stored


def test_conformers_from_a_file(surface, tmp_path):
    system, identity, x = setup("CCCC")
    trans, gauche, data = two_forms(system, x, 0.6, groups=3)
    with Chem.SDWriter(str(tmp_path / "in.sdf")) as writer:
        for y in (trans, gauche):
            writer.write(system.at(y))
    mixing = dict(round_trips=500, closest_copies=9.0, nanoseconds=1.0, acceptance=[])
    surface.setattr(explicit, "simulate", lambda *a, **k: None)
    surface.setattr(explicit, "load", lambda folder: (data, mixing))
    asked = []
    surface.setattr(
        explicit.backends,
        "describe",
        lambda method, options, elements: asked.append((options.solvent, options.xtb)) or {},
    )
    args = dict(solvent="methanol", nanoseconds=1.0)
    job = dict(args, workers=2, xtb="/opt/xtb")
    summary = explicit.populations(tmp_path / "a", tmp_path / "in.sdf", **job)
    assert asked == [("methanol", "/opt/xtb")] and summary["covered"] == pytest.approx(1)
    first, second = json.loads((tmp_path / "a" / "explicit.json").read_text())["conformers"]
    assert first["id"] == "1" and second["id"] == "2"
    gap = relaxed(system, gauche)["energy"] - relaxed(system, trans)["energy"]
    assert first["relative_kcal_mol"] == pytest.approx(0, abs=0.01)
    assert second["relative_kcal_mol"] == pytest.approx(gap, abs=0.01)
    assert fitted(np.array(second["x"]), gauche) > 0.02  # optimized
    explicit.populations(tmp_path / "b", tmp_path / "in.sdf", method=None, **args)
    assert "frames" not in json.loads((tmp_path / "b" / "explicit.json").read_text())
    with pytest.raises(ValueError, match="gfn2 or null"):
        explicit.populations(tmp_path / "c", tmp_path / "in.sdf", method="gxtb", **args)
    surface.setattr(explore, "_relax", lambda job: dict(evaluations=1))
    with pytest.raises(RuntimeError, match="could not optimize these structures: 1, 2"):
        explicit.populations(tmp_path / "d", tmp_path / "in.sdf", **job)


def test_finished_simulations_can_be_analysed_with_new_code(monkeypatch, tmp_path):
    """The code of the worker only matters for blocks that are still missing."""
    system, _, x = setup("CCCC")
    monkeypatch.setattr(explicit, "interpreter", lambda python: "python")
    monkeypatch.setattr(explicit, "_prepare", lambda folder, *rest: dict(order=[]))
    started = []

    def finish(command, **options):
        started.append(command)
        (Path(command[-1]) / "block-0000.npz").touch()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(explicit.subprocess, "run", finish)
    run = lambda **options: explicit.simulate(tmp_path / "a", system, [x], nanoseconds=1.0, **options)
    assert run()["blocks"] == 1 and len(started) == 1
    monkeypatch.setattr(explicit, "digest", lambda path: "new")
    assert run()["blocks"] == 1 and len(started) == 1
    with pytest.raises(ValueError, match="Changed settings"):
        run(solvent="methanol")
    (tmp_path / "a" / "block-0000.npz").unlink()
    with pytest.raises(ValueError, match="Another version"):
        run()

    # Earlier versions had no setting for the bond lengths at the metal and did not correct them.
    (topology := tmp_path / "solute.prmtop").touch()
    run = lambda **options: explicit.simulate(tmp_path / "b", system, [x], topology=topology, nanoseconds=1.0, **options)
    assert run(correct_lengths=False)["blocks"] == 1
    with pytest.raises(ValueError, match="Changed settings"):
        run()
    settings = json.loads((tmp_path / "b" / "settings.json").read_text())
    assert settings.pop("correct_lengths") is False
    (tmp_path / "b" / "settings.json").write_text(json.dumps(settings))
    assert run()["blocks"] == run(correct_lengths=False)["blocks"] == 1 and len(started) == 2


def test_symmetric_ligands_do_not_need_much_memory():
    """Three phenyl groups can be numbered in 48 ways, or 96 with mirror images."""
    system, identity, x = setup("CC(c1ccccc1)(c1ccccc1)c1ccccc1")
    states = explicit.States(system, identity)
    assert len(states.sign) >= 96 and len(states.torsions) <= 18
    frames = x + np.random.default_rng(1).normal(0, 0.03, (20000, *x.shape))
    tracemalloc.start()
    wells, angles = states.fit(frames).assign(frames)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 0.3 * 8 * len(states.sign) * angles.size  # of a complete list
    # The same as a comparison of complete lists
    every = np.array([[s * explicit.dihedrals(frames[:50], [states.torsions[k]])[:, 0] for k in image] for s, image in zip(states.sign, states.image)])
    own = [[np.searchsorted(c, explicit.wrap(a)) % max(1, len(c)) for a, c in zip(row, states.cuts)] for row in every]
    lowest = [min(tuple(int(w[f]) for w in row) for row in own) for f in range(50)]
    assert [tuple(w) for w in wells[:50].tolist()] == lowest


def test_round_trips_and_lattice():
    path = np.array([0, 1, 3, 4, 8, 7, 8, 2, 5, 8, 6])
    assert explicit.round_trips(path[:, None]) == 1
    assert explicit._lattice(27) == [3, 3, 3]
    assert explicit._lattice(9) == [1, 3, 3]


@pytest.mark.skipif(not shutil.which("antechamber"), reason="needs AmberTools")
def test_parameters_keep_order_and_charge(tmp_path):
    mol = Chem.AddHs(Chem.MolFromSmiles("CO"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    gaff.parametrize(mol, [mol.GetConformer().GetPositions()], tmp_path / "a")
    charges = [float(a[8]) for a in gaff._mol2_atoms(tmp_path / "a" / "solute.mol2")]
    assert sum(charges) == pytest.approx(0, abs=1e-5) and charges[1] < -0.5
    silane = Chem.AddHs(Chem.MolFromSmiles("C[Si](C)(C)C"))
    with pytest.raises(ValueError, match="Si"):
        gaff.parametrize(silane, [], tmp_path / "b")


# Simulation worker ---------------------------------------------------------------------------


@pytest.fixture
def worker():
    pytest.importorskip("openmm")
    from PyConSolv.refinement import explicit_worker

    return explicit_worker


def reference(worker, solute, levels, solvent, count, box):
    """Independent build of the scaled system with ordinary forces and explicit parameters."""
    scaled = []
    for level in levels:
        part = dict(solute)
        part["particles"] = [(q * level**0.5, s, e * level) for q, s, e in solute["particles"]]
        part["exceptions"] = [(i, j, q * level, s, e * level) for i, j, q, s, e in part["exceptions"]]
        part["torsions"] = [(*t[:6], t[6] * level) for t in solute["torsions"]]
        scaled.append(part)
    import openmm as mm

    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*np.diag(box))
    bond, angle = mm.HarmonicBondForce(), mm.HarmonicAngleForce()
    torsion, nonbonded = mm.PeriodicTorsionForce(), mm.NonbondedForce()
    nonbonded.setNonbondedMethod(nonbonded.PME)
    nonbonded.setCutoffDistance(worker.CUTOFF)
    nonbonded.setUseSwitchingFunction(True)
    nonbonded.setSwitchingDistance(worker.SWITCH)
    nonbonded.setUseDispersionCorrection(False)
    for part in [*scaled, *[solvent] * count]:
        o = system.getNumParticles()
        for mass, p in zip(part["mass"], part["particles"]):
            system.addParticle(mass)
            nonbonded.addParticle(*p)
        for i, j, *p in part["bonds"]:
            bond.addBond(o + i, o + j, *p)
        for i, j, k, *p in part["angles"]:
            angle.addAngle(o + i, o + j, o + k, *p)
        for i, j, k, l, *p in part["torsions"]:
            torsion.addTorsion(o + i, o + j, o + k, o + l, *p)
        for i, j, *p in part["exceptions"]:
            nonbonded.addException(o + i, o + j, *p)
    for force in (bond, angle, torsion, nonbonded):
        system.addForce(force)
    return system


def test_tempered_energies(worker):
    import openmm as mm
    from openmm import app, unit

    solute = worker.amber(FILES / "glycol.prmtop")
    crd = app.AmberInpcrdFile(str(FILES / "glycol.inpcrd")).positions
    geometry = np.array(crd.value_in_unit(unit.nanometer))
    water, shape = worker.tip3p()
    rng = np.random.default_rng(3)
    box, levels = np.array([4.0, 2.0, 2.0]), np.array([1.0, 0.4])
    centres = np.array([[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]])
    geometry = geometry - geometry.mean(axis=0) + rng.normal(0, 0.004, geometry.shape)
    x = np.array([geometry @ worker.rotation(rng) + c for c in centres])
    grid = np.stack(np.meshgrid(*[np.arange(0.17, b, 0.33) for b in box], indexing="ij"), -1)
    bulk = np.array([shape @ worker.rotation(rng) + g for g in grid.reshape(-1, 3)])
    bulk = worker.insert(x, bulk, box)
    y = np.concatenate([x.reshape(-1, 3), bulk.reshape(-1, 3)])
    platform = mm.Platform.getPlatformByName("Reference"), {}
    system, forces, owner = worker.compose(solute, 2, water, len(bulk), box)
    forces["nonbonded"].setUseDispersionCorrection(False)  # as in production
    job = dict(temperature=300.0)
    run = worker.Simulation(system, forces, owner, job, 0.001, 1.0, 1, platform)
    run.context.setPositions(y)

    def expected(levels):
        other = reference(worker, solute, levels, water, len(bulk), box)
        context = mm.Context(other, mm.VerletIntegrator(0.001), platform[0])
        context.setPositions(y)
        return context.getState(getEnergy=True).getPotentialEnergy()._value

    everything = {0, 1, 3, 4, 5}
    plain, tempered = expected([1, 1]), expected(levels)
    assert run.energy(everything) == pytest.approx(plain, abs=1e-3)
    before, torsion = run.energy({0}), worker.torsion_energy(solute, x)
    run.apply(levels)
    assert run.energy(everything) == pytest.approx(tempered, abs=1e-3)
    # The shortcut used for exchanges: nonbonded energy plus rescaled torsions.
    shortcut = run.energy({0}) - before + ((levels - 1) * torsion).sum()
    assert shortcut == pytest.approx(tempered - plain, abs=1e-3)
    # Torsions about a rigid bond keep their full height.
    bond = solute["torsions"][0][1:3]
    system, forces, owner = worker.compose(solute, 1, water, 0, box, rigid=[bond])
    assert forces["fixed"].getNumTorsions() > 0
    assert worker.torsion_energy(solute, x, rigid=[bond]).max() < torsion.max()


@pytest.mark.parametrize("lattice", [(1, 1, 1), (1, 3, 3), (3, 3, 2), (3, 3, 3)])
@pytest.mark.parametrize("edge", [2.6, 3.4, 4.6])
def test_distance_between_copies(worker, lattice, edge):
    """Only close atoms are compared, with the same result as for all of them."""
    rng = np.random.default_rng(5)
    box, cells = edge * np.array(lattice), np.stack(np.meshgrid(*map(np.arange, lattice)), -1)
    anchors = (cells.reshape(-1, 3) + 0.5) * edge
    x = anchors[:, None] + np.clip(rng.normal(0, 0.6, (len(anchors), 40, 3)), -1.0, 1.0)
    gap = worker.closest(x, anchors, box)
    if len(x) == 1:
        assert gap == box.min()
        return
    pairs = [(a, b) for a in range(len(x)) for b in range(a)]
    shortest = min(worker.apart(x[a], x[b], box).min() for a, b in pairs)
    assert gap == pytest.approx(shortest) if shortest < 1.0 else 1.0 <= gap <= shortest


def test_held_torsions(worker):
    import openmm as mm

    solute = worker.amber(FILES / "glycol.prmtop")
    atoms = [int(a) for a in solute["torsions"][0][:4]]
    x = np.random.default_rng(1).normal(0, 0.2, (2, len(solute["mass"]), 3))
    now = explicit.dihedrals(x, [atoms])[:, 0]
    cases = ((0.5, 0.0, 1), (0.5, 0.2, 1), (0.1, 0.2, 1), (-2.5, 0.4, 1), (-2.5, 0.4, 2), (3.1, 0.0, 2))
    for shift, room, fold in cases:
        wanted = float(np.angle(np.exp(1j * (now[0] + shift))))
        held = [[*atoms, wanted, room, fold]]
        system, forces, owner = worker.compose(solute, 2, dict(solute), 0, [9.0] * 3, held=held)
        context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
        context.setPositions(x.reshape(-1, 3))
        group = {list(forces).index("kept")}
        energy = context.getState(getEnergy=True, groups=group).getPotentialEnergy()._value
        off = np.abs(np.angle(np.exp(1j * fold * (now - wanted)))) / fold
        expected = 0.5 * worker.STIFF * np.maximum(0, off - room) ** 2
        for k in (0, 1):  # the torsion loses its meaning where three atoms are in line
            u, v = x[:, atoms[k]] - x[:, atoms[k + 1]], x[:, atoms[k + 2]] - x[:, atoms[k + 1]]
            sine = np.linalg.norm(np.cross(u, v), axis=1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)
            part = np.minimum(1, sine / np.sin(np.radians(180 - worker.STRAIGHT)))
            expected *= part**2 * (3 - 2 * part)
        assert energy == pytest.approx(expected.sum(), abs=1e-3)
    assert "kept" not in worker.compose(solute, 1, dict(solute), 0, [9.0] * 3)[1]


@pytest.mark.parametrize("bend", [120, 165, 170, 175, 178, 179.99])
def test_held_torsions_let_go_of_straight_ligands(worker, bend):
    """Close to a straight angle, a torsion changes fast. The forces on it had no limit there."""
    import openmm as mm

    solute = worker.amber(FILES / "glycol.prmtop")
    n, angle = len(solute["mass"]), np.radians(bend)
    x = np.random.default_rng(1).normal(0, 0.2, (n, 3))
    x[:4] = [[0.1, 0, 0.1], [0, 0, 0], [0, 0, -0.15], [0, 0.15 * np.sin(angle), -0.15 + 0.15 * np.cos(angle)]]
    held = [[0, 1, 2, 3, 2.0 - np.pi / 2, 0.0, 1]]  # 115 degrees away
    system, forces, _ = worker.compose(solute, 1, dict(solute), 0, [9.0] * 3, held=held)
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(x)
    state = context.getState(getForces=True, getEnergy=True, groups={list(forces).index("kept")})
    force = np.linalg.norm(state.getForces(asNumpy=True)._value, axis=1).max()
    full = 0.5 * worker.STIFF * 2.0**2
    assert force < 2e4  # 9e5 at 179.99 degrees with the full wall
    energy = state.getPotentialEnergy()._value
    assert energy == pytest.approx(full) if bend < 160 else 0 < energy < full
    assert bend < 179 or energy < 0.01 * full


def test_bonds_reach_their_mean_lengths(worker, monkeypatch):
    """Other forces pull on a soft bond, such as one to a metal. Its equilibrium length makes up for them."""
    solute, bond = worker.amber(FILES / "glycol.prmtop"), (0, 1)
    soft = [(i, j, r, 30000.0 if {i, j} == {*bond} else k) for i, j, r, k in solute["bonds"]]
    solute = dict(solute, bonds=soft)
    ((before, wanted),) = [(r, r + 0.02) for i, j, r, _ in soft if {i, j} == {*bond}]
    system, forces, owner = worker.compose(solute, 2, dict(solute), 0, [6.0] * 3)
    forces["nonbonded"].setNonbondedMethod(forces["nonbonded"].NoCutoff)  # much faster here
    crd = worker.app.AmberInpcrdFile(str(FILES / "glycol.inpcrd")).positions
    x, places = np.array(crd.value_in_unit(worker.unit.nanometer)), ([1.5] * 3, [4.5] * 3)
    for c, place in enumerate(places):
        forces["anchor"].addParticle(c * 10, place)
    x = np.concatenate([x - x[0] + place for place in places])
    job = dict(temperature=298.15)
    platform = worker.mm.Platform.getPlatformByName("Reference"), {}
    run = worker.Simulation(system, forces, owner, job, 0.002, 1.0, 1, platform)
    run.context.setPositions(x)
    run.integrator.step(500)

    def mean():
        total = []
        for _ in range(200):
            run.integrator.step(25)
            y = run.positions().reshape(2, 10, 3)
            total.append(np.linalg.norm(y[:, bond[0]] - y[:, bond[1]], axis=1))
        return np.mean(total, axis=0)

    assert abs(mean().mean() - before) > 0.003  # the topology alone does not give its own length
    (length,) = worker.settle(run, solute, 2, [[*bond, wanted]])
    assert mean() == pytest.approx([wanted] * 2, abs=0.004)
    other = worker.with_lengths(solute, [[*bond[::-1], wanted]], [length])
    assert [b for b in other["bonds"] if b not in soft] == [(*bond, pytest.approx(length), 30000.0)]
    monkeypatch.setattr(worker, "FURTHEST", 0.001)
    (length,) = worker.settle(run, solute, 2, [[*bond, wanted + 0.05]])
    assert abs(length - wanted - 0.05) == pytest.approx(0.001)


@pytest.mark.parametrize("lengths", [[], [[0, 1, 0.17]]])
def test_short_run_and_restart(worker, tmp_path, monkeypatch, lengths):
    monkeypatch.setenv("OPENMM_CPU_THREADS", "2")
    quick = dict(minimize=10, melt=50, compress=50, relax=50, heat=50, samples=1, tries=1)
    for steps in (worker.CELL, worker.BOX):
        for key in steps:
            monkeypatch.setitem(steps, key, quick[key])
    monkeypatch.setitem(worker.LENGTHS, "rounds", 1)
    used, compose = [], worker.compose

    def recorded(solute, copies, *rest, **settings):
        if copies:
            used.append({b[:2]: b[2] for b in solute["bonds"]})
        return compose(solute, copies, *rest, **settings)

    monkeypatch.setattr(worker, "compose", recorded)
    for end in ("prmtop", "inpcrd"):
        shutil.copy(FILES / f"glycol.{end}", tmp_path / f"solute.{end}")
    mol = Chem.AddHs(Chem.MolFromSmiles("OCCO"))
    AllChem.EmbedMultipleConfs(mol, 3, randomSeed=2)
    np.save(tmp_path / "starts.npy", [c.GetPositions() for c in mol.GetConformers()])
    job = dict(
        solute="solute.prmtop", solvent="", density=0.997, spacing=2.1, lattice=[3, 1, 1],
        ladder=[1.0, 0.7, 0.4], anchor=1, rigid=[], held=[], lengths=lengths, temperature=298.15,
        stride=10, frames=6, blocks=1, seed=5, platform="auto",
    )  # fmt: skip
    (tmp_path / "job.json").write_text(json.dumps(job))
    worker.main(tmp_path)
    first = np.load(tmp_path / "block-0000.npz")
    assert first["x"].shape == (6, 1, 10, 3) and np.isfinite(first["x"]).all()
    assert (first["gap"] > 0.9).all() and (first["gap"] < 2.7).all()  # the box is still expanded
    assert (np.sort(first["slot"], axis=1) == [0, 1, 2]).all() and first["tally"][0].sum() == 6
    (tmp_path / "job.json").write_text(json.dumps(dict(job, blocks=2)))
    monkeypatch.setenv("PYCONSOLV_CALLER", "1")
    with pytest.raises(SystemExit, match="gone"):
        worker.main(tmp_path)
    monkeypatch.delenv("PYCONSOLV_CALLER")
    worker.main(tmp_path)
    second = np.load(tmp_path / "block-0001.npz")
    assert not np.allclose(second["x"][0], first["x"][-1])
    last = np.load(tmp_path / "restart.npz")
    assert last["blocks"] == 2 and len(last["lengths"]) == len(lengths)
    # The box is built with the lengths of the topology, all parts of the run with the new ones.
    built, *runs = used
    assert len(runs) == 3 and runs[0] == runs[1] == runs[2]
    changed = {pair: length for pair, length in runs[0].items() if length != built[pair]}
    assert changed == {(0, 1): length for length in last["lengths"]}
