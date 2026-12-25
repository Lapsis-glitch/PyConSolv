"""Multilevel search. The force field stands in for GFN2, so no xTB executable is needed."""

from concurrent.futures.process import BrokenProcessPool
import dataclasses
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from PyConSolv.ensemble import Options, __main__ as command_line, backends, explore, run
from PyConSolv.ensemble.identity import Identity
from PyConSolv.ensemble.pairs import PairModel
from PyConSolv.ensemble.search import Numberings, Organic, load_molecule
from PyConSolv.sampling.molecule import TARGETS, embed, wrap


def force_field_energy(x):
    system = explore._worker["system"]
    mol = system.at(np.asarray(x))  # the force field does not keep the molecule alive
    energy = system.field(mol).CalcEnergy()
    return dict(energy=energy, gradient=np.zeros((len(x), 3)).tolist(), gain=-0.5)


def force_field_relax(job):
    system = explore._worker["system"]
    result = system.relax(np.asarray(job[0]), 2000)
    if result.reason:
        return dict(evaluations=12)
    return dict(energy=result.energy, x=result.x.tolist(), evaluations=12)


def crash(x):
    return dict(crash="xTB ended with exit code 137")


def unavailable(x):
    raise AssertionError("A stored result was computed again")


@pytest.fixture
def surface(monkeypatch):
    monkeypatch.setattr(explore, "_energy", force_field_energy)
    monkeypatch.setattr(explore, "_relax", force_field_relax)
    return monkeypatch


def search(smiles, workers=2, budget=1500, record=None, **kwargs):
    mol = load_molecule(Options(smiles=smiles))
    system = Organic(mol)
    identity = Identity(mol, merge_mirrors=True)
    if record is not None:
        kwargs["record"] = record
    return explore.explore(
        system,
        identity,
        dict(method="gfn2"),
        seed=5,
        window=3.0,
        budget=budget,
        workers=workers,
        timeout=60,
        **{"attempts": 60, **kwargs},
    )


def outcome(state):
    rows = [(r["energy"], np.asarray(r["x"]).tolist(), r["seen"]) for r in state.minima.rows]
    return rows, state.history, state.cost


@pytest.mark.parametrize(
    "smiles, rotors, invertible",
    [
        ("NCCO", 3, 0),  # amine, C-C and hydroxyl
        ("NCCCCN", 5, 0),
        ("CNCCO", 3, 1),  # the nitrogen can also invert
        ("CCN(C)CCO", 4, 1),
        ("CN1CCCC1", 0, 1),
        ("NC(=O)CCO", 3, 0),  # a planar amide NH2 does not count
        ("Nc1ccccc1", 0, 1),  # half a turn is the same as inversion
        ("CN(C)c1ccccc1", 1, 1),
        ("CNC(=O)OC", 1, 0),
        ("CN=C(N)N", 0, 2),
        ("CC(C)=NNC", 1, 1),
        ("CS(N)(=O)=O", 1, 0),
        ("CN1[C@H]2CCC[C@@H]1CC2", 0, 1),  # shared by two rings, but the methyl group can move
        ("C1CN2CCC1CC2", 0, 0),
    ],
)
def test_amine_rotors(smiles, rotors, invertible):
    system = Organic(load_molecule(Options(smiles=smiles)))
    assert len(system.q) == rotors
    assert len({frozenset(q[1:3]) for q in system.q}) == rotors
    assert len(system.invertible) == invertible


def test_amine_inversion_is_a_reflection():
    mol = load_molecule(Options(smiles="CNCCO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=3) == 0
    x = mol.GetConformer().GetPositions()
    system = Organic(mol)
    centre = h, n, a, b = system.invertible[0]
    y = system.invert(x, centre)
    moved = np.flatnonzero(np.linalg.norm(x - y, axis=1) > 1e-9)
    assert moved.tolist() == [h]
    for i in (n, a, b):
        assert np.isclose(np.linalg.norm(x[h] - x[i]), np.linalg.norm(y[h] - y[i]))
    assert np.allclose(system.invert(y, centre), x)


@pytest.mark.parametrize(
    "smiles, flips",
    [
        ("CCN(C)C(=O)CCO", 1),
        ("CC(=O)NCCO", 1),
        ("CN(C)C(=O)CCO", 0),
        ("NC(=O)CCO", 0),
        ("O=C1CCCN1", 0),
        ("CCN(CC)C(=O)CO", 1),  # equivalent branches that can be arranged differently
        ("CC(=O)N1CCCCC1", 1),
        ("OCCC=C1CCCCC1", 1),
        ("CC(C)=CCO", 0),
    ],
)
def test_half_turns(smiles, flips):
    mol = load_molecule(Options(smiles=smiles))
    system = Organic(mol)
    assert len(system.flips) == flips
    if flips:
        assert AllChem.EmbedMolecule(mol, randomSeed=3) == 0
        x = mol.GetConformer().GetPositions()
        y = system.flip(x, system.flips[0])
        assert np.linalg.norm(x - y, axis=1).max() > 1
        assert np.allclose(system.flip(y, system.flips[0]), x, atol=1e-6)


@pytest.mark.parametrize(
    "smiles, freedom",
    [
        ("OCCCOc1ccccc1", 0),
        ("OC1CCCCC1", 3),
        ("OC1CCCCCCC1", 5),
        ("C1CCC=CC1", 2),
        ("C1CC1CO", 0),
        ("c1ccc2c(c1)OCCO2", 1),  # partly conjugated
        ("O=C1C=CC(=O)N1CCO", 0),
    ],
)
def test_ring_freedom(smiles, freedom):
    assert Organic(load_molecule(Options(smiles=smiles))).ring_freedom == freedom


def embedded(smiles, seed=3):
    mol = load_molecule(Options(smiles=smiles))
    x = embed(mol, seed, tries=10)
    mol.GetConformer(mol.AddConformer(Chem.Conformer(len(x)))).SetPositions(x)
    return mol, Organic(mol), x


@pytest.mark.parametrize(
    "smiles, rotors, across",
    [
        ("OCC#CCO", 3, 1),
        ("OCCC#CC#CCCO", 5, 1),  # two triple bonds in one straight chain
        ("CC(O)=O", 1, 0),
        ("CCC#N", 0, 0),
        ("OCC#C", 1, 0),
        ("CC#CC", 0, 0),  # turning a methyl group changes nothing
        ("C1CCCCC#CCCC1", 0, 0),
    ],
)
def test_rotors_across_triple_bonds(smiles, rotors, across):
    mol, system, x = embedded(smiles)
    assert len(system.q) == len(system.targets) == rotors and len(system.beyond) == across
    delta = np.linspace(-2.5, 2.0, rotors)
    y = system.rotate(x, delta)
    error = np.abs(wrap(system.angles(y) - system.angles(x) - delta))
    assert error[: rotors - across].max(initial=0) < 0.05  # the chain is not quite straight
    assert error[rotors - across :].max(initial=0) < 1e-6
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        assert np.linalg.norm(y[i] - y[j]) == pytest.approx(np.linalg.norm(x[i] - x[j]), abs=1e-6)


def test_target_angles_next_to_flat_atoms():
    system = Organic(load_molecule(Options(smiles="CCCC(=O)OCC")))
    count = {tuple(sorted(q[1:3])): len(t) for q, t in zip(system.q, system.targets)}
    assert count == {(1, 2): 3, (2, 3): 6, (3, 5): 2, (5, 6): 3}  # the C-O bond is planar
    system = Organic(load_molecule(Options(smiles="COc1ccccc1CC(=O)O")))
    count = {tuple(sorted(q[1:3])): len(t) for q, t in zip(system.q, system.targets)}
    assert count == {(1, 2): 2, (7, 8): 6, (8, 9): 6, (9, 11): 2}


@pytest.mark.parametrize("smiles", ["CNCCO", "CCN(C)CCO", "CCN(C)C(=O)CO", "OCC1CCCCC1"])
def test_fingerprint_sees_more_than_torsions(smiles):
    """Inverted amines, flipped amides and other ring shapes can have the same torsions."""
    mol, system, x = embedded(smiles)
    if system.invertible:
        y = system.invert(x, system.invertible[0])
    elif system.flips:
        y = system.flip(x, system.flips[0])
    else:
        y = embedded(smiles, seed=14)[2]
    y = system.rotate(y, wrap(system.angles(x) - system.angles(y)))
    assert np.abs(wrap(system.angles(y) - system.angles(x))).max() < 1e-3
    assert not Identity(mol, merge_mirrors=True).equivalent(x, y)
    assert np.abs(wrap(system.fingerprint(y) - system.fingerprint(x))).max() > explore.SAME_START


def test_pair_model_finds_untried_low_combination():
    rng = np.random.default_rng(2)
    target = np.array([-np.pi / 3, np.pi / 3, np.pi])
    centres = np.radians([-60, 60, 180])
    states = np.indices((3, 3, 3)).reshape(3, -1).T
    bonus = np.zeros((3, 3))
    bonus[0, 1] = -2.0  # only this pair of the first two torsions is favourable

    def energy(s):
        return 0.5 * (s != 2).sum() + bonus[s[0], s[1]]

    known = [s for s in states if tuple(s) != (0, 1, 2)]
    angles = np.concatenate([centres[known] + rng.normal(0, 0.05, (26, 3)) for _ in range(3)])
    values = np.array([energy(s) for s in known] * 3)
    model = PairModel(angles, values, [TARGETS] * 3, rng)
    assert model.size.tolist() == [3, 3, 3]
    pick = model.centre(model.choose())
    assert np.abs(wrap(pick - target)).max() < 0.15
    for _ in range(4):  # every visit costs 1 kcal/mol
        model.visit([pick])
    assert np.abs(wrap(model.centre(model.choose()) - target)).max() > 1.5


def test_pair_model_respects_mirror_symmetry():
    rng = np.random.default_rng(4)
    angles = np.radians([[62.0, 178.0], [55.0, -65.0], [177.0, 60.0]])
    both, energies = np.concatenate([angles, -angles]), [0.0, 0.4, 0.8] * 2
    model = PairModel(both, energies, [TARGETS] * 2, rng)
    for centres in model.centres:
        assert all(np.abs(wrap(-c - centres)).min() < np.radians(8) for c in centres)
    predicted = model.mean[model._terms(model.state(both))].sum(1)
    assert predicted[:3] == pytest.approx(predicted[3:], abs=1e-6)


def test_contacts_are_imposed():
    mol = load_molecule(Options(smiles="OCCOCCOCCO"))
    contacts = explore.Contacts(Organic(mol))
    rng = np.random.default_rng(1)
    made = [x for x in (contacts.propose(rng) for _ in range(40)) if x is not None]
    assert len(made) >= 20
    shortest = [min(np.linalg.norm(x[h] - x[y]) for h, y, _, _ in contacts.pairs) for x in made]
    assert np.mean(np.array(shortest) < 2.6) > 0.8
    # Without a donor, heavy atoms are brought together instead. Small rigid molecules have none.
    assert explore.Contacts(Organic(load_molecule(Options(smiles="CCCCCCC")))).pairs
    assert not explore.Contacts(Organic(load_molecule(Options(smiles="CCC")))).pairs


def test_pair_model_with_much_data():
    rng = np.random.default_rng(8)
    angles = np.radians([-60, 60, 180])[rng.integers(3, size=(3000, 4))] + rng.normal(0, 0.1, (3000, 4))
    energies = (np.abs(wrap(angles - np.pi)) > 1).sum(1) * 0.5
    known = angles, energies, [TARGETS] * 4
    full = PairModel(*known, np.random.default_rng(1))
    part = PairModel(*known, np.random.default_rng(1), data=1500, pool=30)
    mutated = PairModel(*known, np.random.default_rng(1), data=1500, listed=60)
    for model in (full, part, mutated):
        predicted = model.mean[model._terms(model.state(angles))].sum(1)
        assert np.abs(predicted - energies).max() < 0.2
    assert len(full.pool) == 81 and len(part.pool) == 30 and 20 < len(mutated.pool) <= 60
    # The best combinations are kept, of which those with few visits come first
    assert (np.sort(full.codes) == full.codes).all() and set(part.codes) < set(full.codes)
    score = full.mean[full.terms].sum(1) + full.visits
    assert set(part.codes) == set(full.codes[np.argsort(score, kind="stable")[:30]])


def test_nearest_structure_on_the_torus():
    rng = np.random.default_rng(3)
    torus = explore.Torus(4)
    query = rng.uniform(-np.pi, np.pi, (50, 4))
    assert (torus.distance(query) == np.pi).all()  # nothing is known yet
    known = rng.uniform(-3 * np.pi, 3 * np.pi, (300, 4))
    torus.add(known[:100])
    torus.add(known[100:])
    apart = np.abs(wrap(query[:, None] - known[None])).max(-1)
    assert torus.distance(query) == pytest.approx(apart.min(1), abs=1e-9)
    assert torus.distance([]).shape == torus.near([], 1.0).shape == (0,)
    assert (torus.near(query, 1.0) == (apart.min(1) < 1.0)).all()
    first = apart[:, :120].min(1)
    assert torus.distance(query, first, 120) == pytest.approx(apart.min(1), abs=1e-9)
    torus.add(np.array([[np.pi, 0, 0, 0]]))
    assert torus.distance([[-np.pi, 0, 0, 0]]) == pytest.approx(0, abs=1e-9)


def test_points_added_in_steps_are_all_found():
    rng, torus = np.random.default_rng(4), explore.Torus(3)
    query, known = rng.uniform(-np.pi, np.pi, (40, 3)), np.zeros((0, 3))
    distance, seen = np.full(40, np.pi), 0
    for size in (5, 1, 40, 3, 3, 7, 200, 1, 90):
        new = rng.uniform(-np.pi, np.pi, (size, 3))
        torus.add(new)
        known = np.concatenate([known, new])
        distance, seen = torus.distance(query, distance, seen), torus.count
        brute = np.abs(wrap(query[:, None] - known[None])).max(-1).min(1)
        assert distance == pytest.approx(brute, abs=1e-9)
        assert torus.distance(query) == pytest.approx(brute, abs=1e-9)
        assert wrap(torus.latest(len(known) - 4)) == pytest.approx(wrap(known[-4:]), abs=1e-9)
    sizes = [tree.n for tree in torus.trees()]
    assert sum(sizes) == len(known) == seen and all(a >= 2 * b for a, b in zip(sizes, sizes[1:]))


def test_forecast_learns_the_energy_change_and_the_share_of_new_minima():
    rng, forecast = np.random.default_rng(4), explore.Forecast()
    energy, gain = np.array([-95.0, -98.0]), np.array([-3.0, -1.0])
    assert not forecast.ready and np.array_equal(forecast.change(energy, gain)[0], gain)
    assert forecast.chance(energy + gain + 3, energy, gain) == pytest.approx(0.84, abs=0.03)
    assert (forecast.new(np.array([0.1, 2.0])) == 1).all()
    for k in range(200):
        e, g, distance = rng.uniform(-100, -90), rng.uniform(-5, 0), rng.uniform(0, 2)
        # Higher starts relax further. One in twenty leaves its basin and ends much lower.
        change = 1.4 * g - 0.3 * (e + 100) + rng.normal(0, 0.1) - 8 * (k % 20 == 0)
        forecast.add(e, g, change, distance, rng.random() < distance / 2)
        forecast.costs.append((e, 10 + 0.8 * (e + 100)))
    change, errors = forecast.change(energy, gain)
    expected = 1.4 * gain - 0.3 * (energy + 100)
    assert forecast.ready and len(errors) == 200
    assert change == pytest.approx(expected, abs=0.1)
    for shift, share in ((0.6, 1), (-0.6, 0.05), (-7, 0.05), (-9, 0)):
        chance = forecast.chance(energy + expected + shift, energy, gain)
        assert chance == pytest.approx(share, abs=0.01)
    near, far = forecast.new(np.array([0.05, 1.95]))
    assert near < 0.3 and far > 0.7
    query = np.linspace(-0.1, 2.1, 50)
    rows = np.array(forecast.rows, float)
    alike = np.argsort(np.abs(rows[:, 3] - query[:, None]), axis=1)[:, : forecast.NEAR]
    assert forecast.new(query) == pytest.approx((1 + rows[alike, 4].sum(1)) / (1 + forecast.NEAR))
    # High starts cost more, but a single extreme one is not extrapolated.
    assert forecast.price(np.array([-98.0, -92.0])) == pytest.approx([11.6, 16.4], abs=0.2)
    assert forecast.price(np.array([-91.0, 900.0])) == pytest.approx([17.2, 17.6], abs=0.3)


def test_learned_energies_follow_the_forecast():
    mol = load_molecule(Options(smiles="OCCOCCO"))
    system = Organic(mol)
    state = explore.Explorer(system, Identity(mol, merge_mirrors=True), 1, 3.0, None, None)
    x = system.relax(embed(system.mol, 3, tries=9), 2000).x
    forecast, copies = state.forecast[explore.HELD], len(state.numberings.orders)
    state.learn(x, -100.0)
    state.learn(x, -90.0, -4.0, forecast)
    state.learn(x, np.inf)
    angles, energy = state.known_energies()
    assert angles.shape == (3 * copies, len(system.q)) and copies == 4  # both ends, mirror image
    assert energy[::copies].tolist() == [-100, -94, np.inf]
    for k in range(30):  # experience shows that these starts lose twice as much
        forecast.add(-90.0 + k % 3, -3.0 - k % 2, 2 * (-3.0 - k % 2), 1.0, True)
    assert state.known_energies()[1][::copies] == pytest.approx([-100, -98, np.inf], abs=0.1)


def test_a_clash_loosens_the_hold_on_the_torsions(monkeypatch):
    mol, system, x = embedded("CCCCCCC")
    monkeypatch.setitem(explore._worker, "system", system)
    goal = np.radians([180.0, 60.0, -60.0, 180.0])  # brings two CH2 groups close together
    start = system.rotate(x, wrap(goal - system.angles(x)))
    held, _, strain = explore._settle(("move", start, explore.HELD))
    limit = strain - 0.5
    loose, _, less = explore._settle(("move", start, explore.HELD), limit)
    turned = [np.degrees(np.abs(wrap(system.angles(y) - goal))).max() for y in (held, loose)]
    assert turned[0] < 16 < turned[1] and less < limit


def test_strain_ignores_electrostatics():
    """Hydrogen bonds lower the energy of a glycol, but structures without them are not strained."""
    mol, system, _ = embedded("OCCO")
    free = [system.relax(embed(system.mol, s, tries=9), 2000).x for s in range(1, 13)]
    energy, strain = np.array([(system.evaluate(x), system.strain(x)) for x in free]).T
    assert np.ptp(energy) > 4 and np.ptp(strain) < 2


def test_pair_model_is_tried_again_with_more_data():
    """It did badly at first. Without regular tries it would hardly ever be used again."""
    mol = load_molecule(Options(smiles="CCCCCO"))
    names = []

    class Scripted(explore.Explorer):
        def propose(self, name):
            names.append(name)
            self.learned += [None] * 20
            return [("move", None, explore.HELD)]

        def screen(self, proposals, origin):
            self.relaxations += 100
            self.offer(origin, 100, [0.0 if origin == "pair" else 0.9] * 9, [10.0] * 9)
            return True

        def harvest(self, budget, once=False, size=32):
            return set(names[-1:]) - {"pair"}

    state = Scripted(Organic(mol), Identity(mol, merge_mirrors=True), 1, 3.0, None, None)
    state.minima.rows.append({})
    state.search(20000)
    places = [i for i, name in enumerate(names) if name == "pair"]
    assert len(names) == 200 and len(places) >= 9
    for a, b in zip(places, places[1:]):
        assert b <= 1.25 * a + 4  # each of the others has a first try too


@pytest.mark.parametrize("used, end", [(0, 0), (100, 1)])
def test_search_ends_early_only_after_an_unproductive_second_half(used, end):
    """A search whose operators have hardly any new proposals ends at once."""
    mol = load_molecule(Options(smiles="CCCCCO"))
    found = [2000, 5000, 5900, 11000]

    class Scripted(explore.Explorer):
        def propose(self, name):
            return [("move", None, explore.HELD)]

        def screen(self, proposals, origin):
            self.relaxations += used if self.cost > 11000 else 100
            self.offer(origin, 100, [0.5] * 9, [10.0] * 9)
            return True

        def harvest(self, budget, once=False, size=32):
            hit = found and self.cost >= found[0]
            return {"kick"} if hit and found.pop(0) else set()

    state = Scripted(Organic(mol), Identity(mol, merge_mirrors=True), 1, 3.0, None, None)
    state.minima.rows.append({})
    state.search(10**6)
    assert not found and state.reach == pytest.approx(0.36)
    if end:
        assert 22000 < state.cost < 22000 + 4 * 9 * 100 + 200
    else:
        assert state.cost < 11200


def test_starts_that_leave_their_wells_count_as_strained():
    mol = load_molecule(Options(smiles="CCCC(=O)OCC"))
    system = Organic(mol)
    state = explore.Explorer(system, Identity(mol, merge_mirrors=True), 1, 3.0, None, None)
    x = system.relax(embed(system.mol, 3, tries=9), 2000).x
    forecast, turn = state.forecast[explore.FREE], np.zeros(len(system.q))
    for change in (0.3, 2.0):
        start = dict(energy=-88.0, angles=system.fingerprint(x))
        start["noted"] = state.learn(x, -88.0, -11.0, forecast)
        turn[0] = change
        state.correct(start, -99.5, system.rotate(x, turn))
    copies = len(state.numberings.orders)
    angles, energy = state.known_energies()
    assert energy.tolist() == [-99.5] * copies + [-88.0] * copies
    assert np.abs(wrap(angles[:copies] - state.torsions(x))).max() < 1e-9


def test_pair_model_proposes_each_conformer_once():
    """The three arms are equivalent, so each conformer has six sets of torsions."""
    mol = load_molecule(Options(smiles="CCCNP(=S)(NCCC)NCCC"))
    system = Organic(mol)
    state = explore.Explorer(system, Identity(mol, merge_mirrors=True), 1, 3.0, None, None)
    assert len(state.numberings.orders) == 6
    for seed in range(1, 12):
        x = system.relax(embed(system.mol, seed, tries=50), 2000).x
        x, energy = state.numberings.canonical(x), -100.0 + 0.2 * seed
        state.learn(x, energy)
        state.keep(energy, x, "kick")
        # Found again in another numbering, with an energy just below the first one
        assert not state.keep(energy - 1e-4, state.numberings.copy(x, seed % 6), "kick")
    assert len(state.known) > 6
    for row, torsions in zip(state.minima.rows, state.known, strict=True):
        assert np.abs(wrap(torsions - state.torsions(row["x"]))).max() < 1e-9
    model, goals = state.surrogate(), []
    choose = model.choose
    model.choose = lambda: goals.append(choose()) or goals[-1]
    proposals = [x for _, x in state.pair(24)]
    reached = model.state([system.angles(x) for x in proposals])
    assert (reached == np.array(goals)).all(axis=1).mean() > 0.9
    assert len(state.untried(proposals, explore.HELD)) >= 22
    again = [x for _, x in state.pair(24)]
    assert len(state.untried(proposals + again, explore.HELD)) >= 44


def test_starts_wait_until_they_are_worth_it():
    """No start is lost: those without prospects stay, and are used when discoveries become rare."""
    mol = load_molecule(Options(smiles="OCCO"))
    system, rule = Organic(mol), Identity(mol, merge_mirrors=True)
    state = explore.Explorer(system, rule, 1, 3.0, None, None)
    x = system.relax(embed(system.mol, 3, tries=9), 2000).x
    state.minima.add(-100.0, x)
    far = np.full(len(system.q), 1.0)
    starts = [
        dict(x=x, energy=-97.5 + k, gain=-1.0, angles=far, kind=explore.FREE, origin="kick")
        for k in range(20)
    ]
    waiting = state.queue[explore.FREE]
    waiting.add(starts, state.basins)
    first = state.promising(99)  # without experience, a random choice
    assert len(first) == 16 and len(waiting) == 4
    assert waiting.energy.min() < max(s["energy"] for s in first)
    assert waiting.energy.tolist() == [s["energy"] for s in waiting.starts]
    waiting.add(first, state.basins)
    rng = np.random.default_rng(3)
    for _ in range(40):  # one in ten ends 6 kcal/mol lower than expected
        lucky = rng.random() < 0.1
        energy = rng.uniform(-97, -78)
        state.forecast[explore.FREE].add(energy, -1.0, -1.0 - 6 * lucky, 1.0, True)
        state.forecast[explore.FREE].costs.append((energy, 10))
    assert state.alternative() == 0
    state.offer("kick", 50, [0.9] * 5 + [0.3], [10] * 6)
    best = state.promising(99)
    assert [s["energy"] for s in best] == [-97.5, -96.5] and len(waiting) == 18
    for _ in range(20):  # nothing else works any more
        state.offer("kick", 50)
    assert state.alternative() < 0.003
    rest = [s["energy"] for s in state.promising(99)]
    assert rest == [-95.5, -94.5, -93.5, -92.5, -91.5, -90.5] and len(waiting) == 12


def test_operators_are_judged_by_what_they_promise():
    mol = load_molecule(Options(smiles="OCCO"))
    state = explore.Explorer(Organic(mol), Identity(mol, merge_mirrors=True), 1, 3.0, None, None)
    # The last start would lower the yield, so it does not count.
    state.offer("kick", 50, [0.3] + [0.9] * 5, [10] * 6)
    assert state.promise["kick"] == pytest.approx([4.5, 100])
    state.offer("pair", 50, [1.0] * 10, [5] * 5 + [12] * 5)
    assert state.promise["pair"] == pytest.approx([10, 135])
    assert state.promise["kick"] == pytest.approx([4.5 * 0.95, 95])
    found, spent = state.yields(["kick", "pair"])
    assert state.alternative() == pytest.approx(found[1] / spent[1])
    names = [state.choose(["kick", "pair"]) for _ in range(400)]
    assert 0.6 < names.count("pair") / 400 < 0.95
    # What was seen long ago counts little, so the other one gets another chance.
    for _ in range(60):
        state.offer("kick", 50, [0.9] * 5, [10] * 5)
    assert state.promise["pair"] == pytest.approx([10 * 0.95**60, 135 * 0.95**60])
    names = [state.choose(["kick", "pair"]) for _ in range(400)]
    assert 0.2 < names.count("pair") / 400 < 0.6


def test_starts_of_an_unreliable_operator_count_less():
    mol = load_molecule(Options(smiles="OCCO"))
    system = Organic(mol)
    state = explore.Explorer(system, Identity(mol, merge_mirrors=True), 1, 3.0, None, None)
    state.minima.add(-100.0, system.relax(embed(system.mol, 3, tries=9), 2000).x)
    for k in range(40):
        state.forecast[explore.FREE].add(-95.0, -3.0, -4.0 + k % 2, 1.0, True)
        state.forecast[explore.FREE].costs.append((-95.0, 10))
    starts = [
        dict(energy=-95.0, gain=-3.0, angles=np.full(len(system.q), 1.0), origin=origin)
        for origin in ("kick", "contact")
    ]
    state.trust = {"contact": np.array([0.0, 30.0]), "kick": np.array([12.0, 10.0])}
    state.queue[explore.FREE].add(starts, state.basins)
    plain, chance, price = state.prospects(explore.FREE)
    assert plain[0] == plain[1] > 0.9
    assert chance == pytest.approx([1.0, plain[1] / 4]) and price == pytest.approx([10, 10])
    assert state.prospects(explore.FREE, 1)[1].tolist() == [chance[1]]
    assert [len(part) for part in state.prospects(explore.FREE, 0)] == [0, 0, 0]


@pytest.mark.parametrize(
    "smiles", ["OCCOCCO", "NCCCN", "C[C@H](O)CO", "OCC(CO)CO", "CNCCNC", "OC1CCCCC1", "OCC#CCO"]
)
def test_symmetric_copies_are_the_same_structure(smiles):
    mol = load_molecule(Options(smiles=smiles))
    system, identity = Organic(mol), Identity(mol, merge_mirrors=True)
    x = system.relax(embed(system.mol, 7, tries=20), 5000).x
    atoms = sorted({i for quartet in system.q + system.marks for i in quartet})
    orders = identity.orders(atoms)
    assert (len(orders) > 1) == (smiles != "C[C@H](O)CO")
    for order, sign in orders:
        copy = x[order] * [1, 1, sign]
        assert [system.elements[i] for i in order] == list(system.elements)
        assert identity.equivalent(copy, x)
        # The angles of a copy follow from the numbering without a new geometry.
        expected = sign * system.fingerprint(x[order])
        assert np.abs(wrap(system.fingerprint(copy) - expected)).max() < 1e-9


def field_energy(system, x):
    mol = system.at(x)
    field = AllChem.MMFFGetMoleculeForceField(mol, AllChem.MMFFGetMoleculeProperties(mol))
    return field.CalcEnergy()


@pytest.mark.parametrize(
    "smiles, atoms, twins",
    [
        ("CC(C)CCO", 1, True),
        ("OCC(CO)CO", 1, True),
        ("CCS(=O)(=O)CCO", 1, True),
        ("CCOP(C)(=O)OCC", 1, True),
        ("CC(C)CC(O)CC(C)C", 3, True),
        ("CCCS(=O)CCC", 1, True),
        ("OC1CCCCC1", 1, True),
        ("CC(C)(C)CCO", 1, False),  # turning the methyl groups gives the same structure
        ("CCN(CC)CCO", 0, True),  # the inverted amine
        ("C[C@H](O)CO", 0, False),
    ],
)
def test_exchanged_branches_are_told_apart(smiles, atoms, twins):
    """The same torsions with two equivalent branches exchanged are another conformer."""
    found = 0
    for seed in (13, 14, 15):
        mol, system, x = embedded(smiles, seed=seed)
        identity = Identity(mol, merge_mirrors=True)
        numberings = Numberings(system, identity)
        assert len(system.hands) == atoms

        def right_handed(x):
            return all(np.linalg.det(x[near[:3]] - x[c]) > 0 for c, near in system.hands.items())

        x = numberings.canonical(x)
        known, energy = numberings.fingerprints(x), field_energy(system, x)
        assert right_handed(x)
        for k in range(len(numberings.orders)):
            copy = numberings.copy(x, k)
            assert right_handed(copy) and identity.equivalent(copy, x)
            assert field_energy(system, copy) == pytest.approx(energy, abs=1e-6)
            assert np.abs(wrap(system.fingerprint(copy) - known[k])).max() < 1e-9
        for order in numberings.exchanges:
            y = x[order]
            assert field_energy(system, y) == pytest.approx(energy, abs=1e-6)
            same = numberings.fingerprints(numberings.canonical(y))
            assert np.abs(wrap(same[:, None] - known)).max(2).min(1).max() < 1e-9
            # The torsions of the other numbering, given to the first one
            twin = system.rotate(x, wrap(system.angles(y) - system.angles(x)))
            if not identity.equivalent(twin, x):
                found += 1
                distance = np.abs(wrap(system.fingerprint(twin) - known)).max(1).min()
                assert distance > explore.SAME_BASIN
    assert (found > 0) == twins


@pytest.mark.parametrize(
    "smiles",
    [
        "NCCCO",
        "Nc1ccc(CCO)cc1",
        "CNc1ccccc1CCO",
        "OCC[C@@H]1COc2ccccc2O1",
        "O=C1C[C@H](CCO)Oc2ccccc21",
        "O=C(CCO)N1CCOCC1",
        "CCCN(CCC)C=O",
        "OCCC=C1CCCCC1",
        "OCCON=C1CCCCC1",
    ],
)
def test_no_minimum_hides_another_one(smiles):
    """Minima that count as different also have to differ in the angles that the search looks at."""
    mol = load_molecule(Options(smiles=smiles))
    system, identity = Organic(mol), Identity(mol, merge_mirrors=True)
    numberings, archive = Numberings(system, identity), explore.Archive(identity)
    for seed in range(1, 31):
        x = embed(mol, seed, tries=10)
        starts = [x, *(system.flip(x, q) for q in system.flips)]
        for x in starts + [system.invert(x, q) for x in starts for q in system.invertible]:
            result = system.relax(x, 2000)
            if not result.reason:
                archive.add(result.energy, numberings.canonical(result.x))
    prints = [numberings.fingerprints(row["x"]) for row in archive.rows]
    assert len(prints) > 4
    for i, one in enumerate(prints):
        for other in prints[:i]:
            assert np.abs(wrap(other - one[0])).max(1).min() > explore.SAME_BASIN


@pytest.mark.parametrize(
    "smiles, moves",
    [
        ("C1COCCOCCOCCO1", 60),
        ("C[C@H]1CCCC(=O)O[C@@H](C)C[C@H](O)CC1", 44),
        ("C1CCCCC2(CCC1)CCCCC2", 27),  # a spiro atom does not tie two parts of a ring to each other
        ("O=C1COc2ccccc2COCCOCCN1", 45),  # but fused rings do
        ("C1CCCC[C@@H]2CCCC[C@H]2CCC1", 24),
        ("OC1CCCCC1", 0),  # small rings are only embedded
        ("OCCc1ccccc1", 0),
    ],
)
def test_ring_moves_keep_bonds_and_stereocentres(smiles, moves):
    mol, system, x = embedded(smiles)
    x = system.relax(x, 5000).x  # as in a search. Others can have angles of nearly 180 degrees.
    bonds = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()])
    near = {a.GetIdx(): [n.GetIdx() for n in a.GetNeighbors()] for a in mol.GetAtoms()}
    centres = np.array([(i, *others[:3]) for i, others in near.items() if len(others) == 4])

    def shape(x):
        lengths = np.linalg.norm(x[bonds[:, 0]] - x[bonds[:, 1]], axis=1)
        return lengths, np.linalg.det(x[centres[:, 1:]] - x[centres[:, :1]]) > 0

    assert len(system.cranks) == moves
    for part in system.cranks:
        for angle in (None, 1.0, -2.0, 3.0):
            y = system.crank(x, part, angle)
            assert angle is None or np.abs(y - x).max() > 0.2
            for new, old in zip(shape(y), shape(x)):
                np.testing.assert_allclose(new, old, atol=1e-9)
        # The part that turns ends up on the other side, and doing it twice changes nothing.
        back = system.crank(system.crank(x, part), part)
        np.testing.assert_allclose(back, x, atol=1e-6)


def test_ring_moves_reach_other_ring_shapes():
    """One crown ether minimum leads to many others, without any new embedding."""
    mol, system, x = embedded("C1COCCOCCOCCO1")
    identity = Identity(mol, merge_mirrors=True)
    archive = explore.Archive(identity)
    first = system.relax(x, 2000)
    archive.add(first.energy, first.x)
    for part in system.cranks:
        result = system.relax(system.tidy(system.crank(first.x, part)), 2000)
        if not result.reason and not system.validated(result.x):
            archive.add(result.energy, result.x)
    assert len(archive.rows) > 10


def test_amide_without_other_torsions_is_flipped(surface):
    state = search("CC(=O)NC", workers=1, budget=300)
    assert len(state.minima.rows) == 2


def test_first_optimizations_may_fail(surface):
    original, failed = explore.Explorer.computed, []

    def computed(self, kind, function, jobs):
        rows = original(self, kind, function, jobs)
        if kind == "relax" and not failed:
            failed.append(len(jobs))
            return [dict(evaluations=12) for _ in rows]
        return rows

    surface.setattr(explore.Explorer, "computed", computed)
    state = search("OCCOCCO", budget=1500)
    assert len(failed) == 1 and state.lost["failed"] == failed[0] and len(state.low()) > 3


def test_classes_that_became_equal_are_listed_once(surface, tmp_path):
    options = Options(smiles="NCCO", refine="gfn2", explore=600, workers=2)
    once = run(tmp_path / "once", options)["stages"][0]["distinct"]
    original = explore.explore

    def doubled(*args, **kwargs):
        state = original(*args, **kwargs)
        minima = state.minima
        row = minima.rows[int(state.low()[0])]
        minima.energies[len(minima.rows)] = row["energy"] + 0.001
        minima.rows.append(dict(row, energy=row["energy"] + 0.001))
        return state

    surface.setattr(explore, "explore", doubled)
    assert run(tmp_path / "twice", options)["stages"][0]["distinct"] == once


def test_search_is_independent_of_workers_and_complete(surface):
    one, three = (search("NCCO", workers=n, budget=6000) for n in (1, 3))
    assert outcome(one) == outcome(three)
    # It ended because even a closer look at known structures found nothing more.
    assert one.cost < 6000 and one.reach == pytest.approx(0.36) and one.late() < 0.5
    # Every low minimum of an independent embedding search has to be present.
    mol = load_molecule(Options(smiles="NCCO"))
    system = Organic(mol)
    reference = explore.Archive(Identity(mol, merge_mirrors=True))
    for i in AllChem.EmbedMultipleConfs(mol, 300, randomSeed=9):
        r = system.relax(mol.GetConformer(i).GetPositions(), 2000)
        if not r.reason:
            reference.add(r.energy, r.x)
    found = [one.minima.rows[i] for i in one.low(3.2)]
    for i in reference.low(3.0):
        row = reference.rows[i]
        assert any(reference.identity.equivalent(row["x"], f["x"]) for f in found)


def test_search_respects_budget(surface):
    state = search("OCCCCO", budget=700)
    assert 700 <= state.cost < 700 + 1000
    assert state.history[-1]["cost"] == state.cost
    middle = (state.seeded["cost"] + state.cost) / 2
    half = [state.minima.rows[i]["cost"] > middle for i in state.low()]
    assert 0 < state.late() == sum(half) / len(half) <= 1


def test_small_budget_limits_the_start(surface):
    state = search("OCCCCCCO", budget=200, attempts=0)
    assert state.seeded["attempts"] == 50 and state.minima.rows


def test_supplied_geometry_is_the_first_start(surface):
    mol, system, x = embedded("OCCCCO")
    identity = Identity(mol, merge_mirrors=True)
    state = explore.explore(
        system, identity, {}, seed=1, window=3.0, budget=1, workers=1, timeout=9, attempts=1
    )
    (row,) = state.classical.rows
    assert identity.equivalent(row["x"], system.relax(system.tidy(x), 2000).x)


def test_operator_that_builds_nothing_is_dropped(surface):
    state = search("OCC#CCO", budget=3000)  # its hydroxyl groups cannot reach each other
    assert state.operators["contact"]["proposals"] == explore.OPERATORS["contact"][2]
    assert state.operators["kick"]["proposals"] > 2 * explore.OPERATORS["kick"][2]


def test_crashed_program_stops_the_search_and_is_not_stored(surface):
    store = {}

    def record(tag, meta, calculate):
        store[tag] = calculate()
        return store[tag]

    surface.setattr(explore, "_energy", crash)
    with pytest.raises(RuntimeError, match="jobs failed. xTB ended with exit code 137"):
        search("NCCO", record=record)
    assert not store


def test_stored_batches_are_reused(surface):
    store = {}

    def record(tag, meta, calculate):
        if tag in store:
            assert store[tag][0] == meta
        else:
            store[tag] = (meta, calculate())
        return json.loads(json.dumps(store[tag][1]))

    first = search("NCCO", record=record)
    surface.setattr(explore, "_energy", unavailable)
    surface.setattr(explore, "_relax", unavailable)
    assert outcome(search("NCCO", record=record)) == outcome(first)


def test_workflow_and_resume(surface, tmp_path):
    def optimize(folder, info, elements, x, timeout):
        return dict(x=np.asarray(x).tolist(), energy=-25.0, lowest_cm=55)

    describe = lambda m, o, e: dict(method=m, solvent=o.solvent, executable="", frequencies=True)
    surface.setattr(backends, "describe", describe)
    surface.setattr(backends, "optimize", optimize)
    cfg = Options(smiles="OCCO", refine="gfn2", explore=600, frequencies=True, workers=2)
    summary = run(tmp_path, cfg)
    search_stage, final = summary["stages"]
    assert search_stage["method"] == "search" and search_stage["surface"] == "gfn2"
    assert final["attempts"] == search_stage["distinct"] > 3
    assert (tmp_path / "search.sdf").exists() and summary["final_sdf"] == "gfn2.sdf"
    surface.setattr(explore, "_energy", unavailable)
    surface.setattr(explore, "_relax", unavailable)
    assert run(tmp_path, cfg) == summary
    # After running out of memory, the same search has to go on with fewer workers.
    assert run(tmp_path, dataclasses.replace(cfg, workers=1)) == summary
    assert json.loads((tmp_path / "manifest.json").read_text())["config"]["workers"] == 1
    with pytest.raises(ValueError, match="settings changed"):
        run(tmp_path, dataclasses.replace(cfg, seed=cfg.seed + 1))


def test_search_result_is_final_without_frequencies(surface, tmp_path):
    describe = lambda m, o, e: dict(method=m, solvent=o.solvent, executable="", frequencies=False)
    surface.setattr(backends, "describe", describe)
    cfg = Options(smiles="OCCO", refine="gfn2", explore=600, workers=2)
    summary = run(tmp_path, cfg)
    assert [s["method"] for s in summary["stages"]] == ["search"]
    assert summary["complete"] and summary["final_sdf"] == "search.sdf"
    energies = [r["energy"] for r in json.loads((tmp_path / "search.json").read_text())]
    assert energies == sorted(energies) and energies[-1] - energies[0] <= cfg.window


@pytest.mark.parametrize(
    "bad",
    [
        dict(refine="none"),
        dict(refine="mace"),
        dict(policy="flow"),
        dict(adaptive=True),
        dict(rescue=2),
        dict(window=0),
        dict(explore=-1),
        dict(limit=-1),
        dict(limit=5),
        dict(attempts=50),
        dict(dft=2, dft_start="source"),
    ],
)
def test_options_are_checked(bad):
    with pytest.raises(ValueError):
        Options(**{**dict(smiles="CCO", refine="gfn2", explore=100), **bad}).validate()


def test_a_killed_worker_is_explained(monkeypatch, tmp_path, capsys):
    def broken(output, options):
        raise BrokenProcessPool("terminated abruptly")

    monkeypatch.setattr(command_line, "run", broken)
    arguments = ["--smiles", "CCO", "--refine", "gfn2", "--explore", "100"]
    with pytest.raises(SystemExit) as end:
        command_line.main(arguments + ["--output", str(tmp_path)])
    assert end.value.code == 1 and "fewer --workers" in capsys.readouterr().err


@pytest.mark.skipif(not Path("/proc/self").exists(), reason="needs /proc")
@pytest.mark.parametrize("cause", ["killed worker", "interrupt", "all workers killed"])
def test_an_interrupted_search_ends(cause):
    """The jobs are large, as in long searches. Python 3.10 alone waits forever then."""
    code = """
import multiprocessing, signal, time
from PyConSolv.ensemble import Options
from PyConSolv.ensemble.__main__ import _terminate
from PyConSolv.ensemble.explore import started
from PyConSolv.ensemble.search import load_molecule
if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _terminate)
    mol = load_molecule(Options(smiles="OCCO"))
    with started(3, mol, {}, 1) as pool:
        list(pool.map(time.sleep, [0.5] * 3))
        nap = "__import__('time').sleep(60)", dict(large=bytes(10**6))
        jobs = [pool.submit(eval, *nap) for _ in range(9)]
        time.sleep(0.5)
        print(*[p.pid for p in multiprocessing.active_children()], flush=True)
        for job in jobs:
            job.result()
"""
    parent = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    workers = [int(p) for p in parent.stdout.readline().split()]
    assert len(workers) == 3
    try:
        if cause == "interrupt":  # Ctrl+C reaches all processes
            os.killpg(parent.pid, signal.SIGINT)
        for worker in workers if cause == "all workers killed" else workers[:1]:
            if cause != "interrupt":
                os.kill(worker, signal.SIGKILL)
        assert parent.wait(timeout=20) != 0
        assert not any(Path(f"/proc/{p}").exists() for p in workers)
    finally:
        try:
            os.killpg(parent.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_two_threads_may_close_the_queue_of_a_pool():
    """After an error, the search and the pool do so at the same time. Python waited forever in the end."""
    code = """
import multiprocessing, multiprocessing.connection as connection, os, signal, threading, time
from PyConSolv.ensemble import Options
from PyConSolv.ensemble.explore import started
from PyConSolv.ensemble.search import load_molecule
close = connection.Connection._close
def slowly(one):  # so that the other thread comes here as well
    time.sleep(0.3)
    close(one)
if __name__ == "__main__":
    mol = load_molecule(Options(smiles="OCCO"))
    connection.Connection._close = slowly
    with started(1, mol, {}, 1) as pool:
        pool.submit(int).result()
        worker = multiprocessing.active_children()[0].pid
        os.kill(worker, signal.SIGSTOP)  # it does not see yet that it has to stop
        threading.Timer(1.5, os.kill, (worker, signal.SIGCONT)).start()
        raise KeyError("this one")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=25)
    assert done.returncode == 1 and "KeyError: 'this one'" in done.stderr
    assert done.stderr.count("Traceback") == 1


@pytest.mark.parametrize("number, code", [(signal.SIGINT, -signal.SIGINT), (signal.SIGTERM, 143)])
def test_an_interrupt_while_the_workers_start(number, code):
    """It has to wait until all of them have started. Python would lose it or forget some workers."""
    script = """
import multiprocessing.process, os, signal, sys
from PyConSolv.ensemble import Options
from PyConSolv.ensemble.__main__ import _terminate
from PyConSolv.ensemble.explore import started
from PyConSolv.ensemble.search import load_molecule
begin, count = multiprocessing.process.BaseProcess.start, []
def start(process):
    begin(process)
    count.append(process)
    if len(count) == 2:
        os.kill(os.getpid(), int(sys.argv[1]))
if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, _terminate)
    mol = load_molecule(Options(smiles="OCCO"))
    multiprocessing.process.BaseProcess.start = start
    with started(3, mol, {}, 1) as pool:
        pool.submit(abs, 1).result()
"""
    command = [sys.executable, "-c", script, str(int(number))]
    parent = subprocess.Popen(command, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        assert parent.wait(timeout=30) == code
        with pytest.raises(ProcessLookupError):  # nobody is left in its group
            os.killpg(parent.pid, 0)
    finally:
        if parent.poll() is None:
            os.killpg(parent.pid, signal.SIGKILL)


def test_workers_end_at_a_signal():
    """Also in a pool that another thread has started, which cannot change the handlers of its process."""
    mol, seen = load_molecule(Options(smiles="OCCO")), []

    def look():
        with explore.started(1, mol, {}, 1) as pool:
            seen.append(list(pool.map(signal.getsignal, explore.STOPS)))

    before = [signal.getsignal(number) for number in explore.STOPS]
    look()
    thread = threading.Thread(target=look)
    thread.start()
    thread.join(30)
    assert seen == [[explore._exit] * 2] * 2
    assert [signal.getsignal(number) for number in explore.STOPS] == before


@pytest.mark.skipif(not Path("/proc/self").exists(), reason="needs /proc")
def test_a_timeout_ends_what_a_program_has_started(tmp_path):
    command = ["sh", "-c", "sleep 60 & echo $! > child; wait"]
    with pytest.raises(subprocess.TimeoutExpired):
        backends.launch(command, tmp_path, subprocess.DEVNULL, 1)
    child = Path("/proc") / (tmp_path / "child").read_text().strip()
    deadline = time.monotonic() + 10

    def running():
        try:
            return ") Z " not in (child / "stat").read_text()
        except OSError:  # it has ended
            return False

    while running() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not running()


@pytest.mark.skipif(not Path("/proc/self").exists(), reason="needs /proc")
def test_nothing_outlives_a_killed_search():
    code = """
import multiprocessing, time
from concurrent.futures import ProcessPoolExecutor
from PyConSolv.ensemble import Options
from PyConSolv.ensemble import backends
from PyConSolv.ensemble.explore import _start
from PyConSolv.ensemble.search import load_molecule
def program(_):  # stands in for xTB
    backends.launch(["sleep", "50"], None, None, 60)
def running():
    return [p for p in os.listdir("/proc") if p.isdigit() and mark in environment(p)]
def environment(p):
    try:
        return open(f"/proc/{p}/environ").read() if open(f"/proc/{p}/comm").read() == "sleep\\n" else ""
    except OSError:
        return ""
if __name__ == "__main__":
    import os
    os.environ["SEARCH_TEST"] = str(os.getpid())
    mark = f"SEARCH_TEST={os.getpid()}"
    mol = load_molecule(Options(smiles="OCCO"))
    pool = ProcessPoolExecutor(2, initializer=_start, initargs=(mol, {}, 1))
    list(pool.map(abs, range(8)))
    jobs = [pool.submit(program, i) for i in range(2)]
    while len(running()) < 2:
        time.sleep(0.05)
    print(*[p.pid for p in multiprocessing.active_children()], *running(), flush=True)
    time.sleep(60)
"""
    parent = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    workers = [Path(f"/proc/{p}") for p in parent.stdout.readline().split()]
    assert len(workers) == 4 and all(w.exists() for w in workers)
    parent.send_signal(signal.SIGKILL)
    parent.wait()
    deadline = time.monotonic() + 20
    while any(w.exists() for w in workers) and time.monotonic() < deadline:
        time.sleep(0.1)
    alive = [w for w in workers if w.exists()]
    for w in alive:
        os.kill(int(w.name), signal.SIGKILL)
    assert not alive
