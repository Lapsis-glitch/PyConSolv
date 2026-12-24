"""Checks of the M8 scoring rules with made-up data."""

import json
from pathlib import Path

import numpy as np
import pytest
from rdkit.Chem import AllChem, rdMolTransforms

from PyConSolv.ensemble import Options, identity
from PyConSolv.ensemble.search import load_molecule


@pytest.fixture
def score(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import m8_score

    return m8_score


def test_a_structure_counts_for_every_class_it_matches(score):
    mol = load_molecule(Options(smiles="OCCO"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    hydrogen = next(n.GetIdx() for n in mol.GetAtomWithIdx(0).GetNeighbors() if n.GetAtomicNum() == 1)

    def turned(angle):
        rdMolTransforms.SetDihedralDeg(mol.GetConformer(), 3, 2, 1, 0, 60.0)
        rdMolTransforms.SetDihedralDeg(mol.GetConformer(), 2, 1, 0, hydrogen, angle)
        return mol.GetConformer().GetPositions()

    rule = identity.Identity(mol, merge_mirrors=True)
    first, between, last = turned(60.0), turned(90.0), turned(120.0)
    assert rule.equivalent(first, between) and rule.equivalent(between, last)
    assert not rule.equivalent(first, last)
    # `between` has a lower energy than the class of `last`, which does not exist yet at that point.
    rows = score.pooled(rule, [(0.0, first, "crest"), (0.1, between, 7.0), (0.2, last, "rotamer")])
    assert [(r["crest"], r["rotamer"], r["found_at"]) for r in rows] == [
        (True, False, 7.0),
        (False, True, 7.0),
    ]
    rows = score.pooled(rule, [(0.0, first, 9.0), (0.1, between, 7.0), (0.9, first, "crest")])
    assert [(r["crest"], r["found_at"]) for r in rows] == [(False, 7.0), (True, None)]


def test_ratio_and_interval(score):
    assert score.capped(0.9, 0.6) == pytest.approx(1.5)
    assert (score.capped(1.0, 0.0), score.capped(0.0, 1.0)) == (2.0, 0.5)
    assert np.allclose(score.geometric([1.2, 1.2, 1.2]), 1.2)
    middle, low, high = score.geometric([1.0, 4.0])
    half = 12.7062 * np.log(4) / 2  # Student's t with one degree of freedom
    assert np.allclose([middle, low, high], [2.0, 2 * np.exp(-half), 2 * np.exp(half)], rtol=1e-4)


def record(energies, crest, found_at, shares=None, **cost):
    rows = [
        dict(energy=e, x=[], crest=c, rotamer=False, found_at=f, degeneracy=1)
        for e, c, f in zip(energies, crest, found_at)
    ]
    cost = dict(dict(calls=300.0, cpu=1.0, seed=1, budget=400, errors=[]), **cost)
    return dict(
        rows=rows,
        shares=shares or {},
        heavy=dict(crest=0, pyconsolv=1, both=2),
        flips=0,
        removed_below_the_lowest_minimum=0,
        failed={},
        crest=dict(calls=1000, cpu=2.0, seed=1, restarts=0),
        pyconsolv=cost,
    )


def test_coverage_corrects_for_saddle_points_and_time(score):
    d = record([0, 1, 2, 2.9, 3.1], [1, 1, 0, 0, 1], [10, None, 20, 500, None])
    assert score.coverage(d) == pytest.approx((2 / 4, 3 / 4, 4))
    assert score.coverage(d, limit=100)[1] == pytest.approx(2 / 4)
    d["shares"] = dict(pyconsolv=dict(sampled=4, minima=2), both=dict(sampled=1, minima=1))
    assert score.coverage(d) == pytest.approx((2 / 3, 2 / 3, 3))


def test_table_applies_the_rules(score, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(score, "VERIFIED", tmp_path)
    monkeypatch.setattr(score, "CREST", tmp_path / "crest")
    names = ["F7-1", "F7-2", "F9-1"]
    full = record([0, 1, 2, 2.5], [1, 1, 0, 1], [10, 260, 20, 30])
    for name in names[:2]:
        (tmp_path / f"{name}-5-water.json").write_text(json.dumps(full))
    with pytest.raises(SystemExit, match="F9-1"):
        score.table(tmp_path / "out.csv", 5, "water", names)
    # The first attempt failed, so its whole budget counts as well.
    late = record([0, 1, 2, 2.5], [1, 1, 0, 1], [10, 260, 20, 30], errors=["killed"])
    (tmp_path / "F9-1-5-water.json").write_text(json.dumps(late))
    rows = score.table(tmp_path / "out.csv", 5, "water", names)
    assert [r["call_share"] for r in rows] == pytest.approx([0.3, 0.3, 0.7])
    assert rows[0]["ratio"] == pytest.approx(4 / 3)
    assert rows[0]["ratio_at_0.25"] == pytest.approx(1.0)
    for relative, verdict in ((1.4, "GOAL MET"), (3.0, "GOAL NOT MET")):
        monkeypatch.setattr(score, "RELATIVE_CPU", relative)
        score.report(rows)
        text = capsys.readouterr().out
        assert verdict in text
        assert ("second test NOT MET" in text) == (relative == 1.4)


def test_frames_are_compared_with_independent_ones(score, monkeypatch, tmp_path):
    import m8_quench

    system, _ = m8_quench.setup("CCCCC")
    AllChem.EmbedMolecule(system.mol, randomSeed=1)
    x = system.mol.GetConformer().GetPositions()

    def turned(*degrees):
        return system.rotate(x, np.radians(degrees) - system.angles(x)).tolist()

    straight, bent, folded = turned(180, 180), turned(180, 65), turned(65, 65)
    # Two frames from each of three groups. One could not be optimized.
    np.savez(
        tmp_path / "F-5-water.npz",
        group=[0, 0, 1, 1, 2, 2],
        label=[0, 1, 0, 2, 0, -1],
        x=[straight, bent, folded],
        energy=[0.0, 1.0, 3.5],
        evaluations=54,
        missing=0.4,
    )
    pool = [
        dict(energy=0.0, x=straight, crest=True, rotamer=False),
        dict(energy=0.9, x=bent, crest=False, rotamer=False),
    ]
    (tmp_path / "F-5-water.json").write_text(json.dumps(dict(rows=pool)))
    (tmp_path / "crest.json").write_text(json.dumps(dict(rows=pool[:1])))
    (tmp_path / "F-5-water").mkdir()
    (tmp_path / "F-5-water" / "search.json").write_text(json.dumps(pool[:1]))
    (tmp_path / "F-5-water" / "cost.json").write_text(json.dumps(dict(calls=40)))
    for key in ("ROOT", "VERIFIED", "SEARCH"):
        monkeypatch.setattr(m8_quench, key, tmp_path)
    monkeypatch.setattr(m8_quench, "crest_run", lambda name, solvent: tmp_path / "crest")
    monkeypatch.setattr(m8_quench, "crest_calls", lambda name, solvent: 100)
    monkeypatch.setattr(m8_quench, "rotamers", lambda *a: [dict(energy=3.4, x=folded)])
    r = m8_quench.coverage(("F", "CCCCC", 5, "water"))
    assert (r["conformers"], r["frames"], r["failed"], r["evaluations"]) == (3, 6, 1, 54)
    assert (r["crest"], r["crest_all"], r["search"]) == (0.6, 0.8, 0.6)
    # bent and folded each occur in one group only, so the other two groups do not supply them.
    assert r["final"] == pytest.approx((0.5 + 0.5 + 1) / 3, abs=1e-4)
    assert (r["low"], r["crest_low"], r["search_low"]) == (2, 0.5, 0.5)
    assert (r["within_3"], r["within_4"]) == (0.8, 1.0)
