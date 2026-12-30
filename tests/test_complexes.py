"""Metal complexes in the conformer search. UFF stands in for GFN2, as in test_explore.py."""

from functools import lru_cache, partial
from itertools import combinations, permutations
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation

from PyConSolv.ensemble import Options, backends, explore, workflow
from PyConSolv.ensemble.__main__ import main
from PyConSolv.ensemble.complexes import (
    Complex,
    ComplexIdentity,
    connect,
    described,
    load_complex,
    perceive,
    read_xyz,
    write_structures,
    Softened,
)
from PyConSolv.ensemble.identity import DistanceIndex
from PyConSolv.ensemble.optimizer import Internal, Transfer, minimize
from PyConSolv.ensemble.search import Numberings, Organic
from PyConSolv.ensemble.surface import BOHR, engine
from PyConSolv.refinement import explicit, quench
from PyConSolv.sampling.molecule import wrap
from PyConSolv.refinement.topology import atom_order, balanced, compared, fitting, loose, metal_bonds, misfit, read

TESTS = Path(__file__).parent
FILES = TESTS / "Testfiles" / "complexes"
REFERENCE = TESTS / "TestReference" / "MCPB_setup"
CHARGES = {"XIYHIX": -1, "HIVCOH": -1, "GIGKUG": 1, "UWIJAO": 1, "TUTJUN": -1}
NAMES = ["cisplatin", "HUJMUU", "KABKOO", "XIYHIX", "KESTOU", "YESTOJ", "HEKHUA"]
CHELATES = ["METLAY", "UWIJAO", "TUTJUN"]  # with a carboxylate, a nitrate and a dithiophosphate


def path(name):
    return REFERENCE / "input.xyz" if name == "cisplatin" else FILES / f"{name}.xyz"


@lru_cache
def setup(name):
    system = Complex(load_complex(path(name), CHARGES.get(name, 0)))
    return system, ComplexIdentity(system)


def side(mol, i, j):
    """Atoms on the side of j if the bond between i and j is cut."""
    found, todo = {j}, [j]
    while todo:
        for n in mol.GetAtomWithIdx(todo.pop()).GetNeighbors():
            if n.GetIdx() not in found | {i}:
                found.add(n.GetIdx())
                todo.append(n.GetIdx())
    return sorted(found)


def turned(system, x, i, j, degrees):
    """Turn everything on the side of j about the bond from i to j."""
    atoms, axis = side(system.mol, i, j), x[j] - x[i]
    a, b, c = axis / np.linalg.norm(axis)
    k, t = np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]]), np.radians(degrees)
    rotation = np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k
    y = x.copy()
    y[atoms] = (x[atoms] - x[i]) @ rotation.T + x[i]
    return y


def turned_away(x, centre, a, b, degrees):
    """Position of a after opening the angle between a, the centre and b."""
    u, v = x[a] - x[centre], x[b] - x[centre]
    k = np.cross(v, u) / np.linalg.norm(np.cross(v, u))
    t = np.radians(degrees)
    return x[centre] + np.cos(t) * u + np.sin(t) * np.cross(k, u) + (1 - np.cos(t)) * (k @ u) * k


def swapped(system, x, metal, a, b):
    """Two ligands with their places at the metal exchanged."""
    y = x.copy()
    for old, new in ((a, b), (b, a)):
        u, v = (w / np.linalg.norm(w) for w in (x[old] - x[metal], x[new] - x[metal]))
        s, c = np.cross(u, v), u @ v
        k = np.array([[0, -s[2], s[1]], [s[2], 0, -s[0]], [-s[1], s[0], 0]])
        atoms = side(system.mol, metal, old)
        y[atoms] = (x[atoms] - x[metal]) @ (np.eye(3) + k + k @ k / (1 + c)).T + x[metal]
    return y


def mercury(smiles, i, j):
    """A compound with a mercury atom in the bond between two atoms of an organic molecule."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    AllChem.MMFFOptimizeMolecule(mol)
    x = mol.GetConformer().GetPositions()
    bond = x[j] - x[i]
    axis = bond / np.linalg.norm(bond)
    x[side(mol, i, j)] += 4.1 * axis - bond
    system = Complex(perceive([*(a.GetSymbol() for a in mol.GetAtoms()), "Hg"], np.vstack([x, x[i] + 2.05 * axis])))
    return system, ComplexIdentity(system)


def one_armed(smiles):
    """Trichloridoplatinate with a diamine that is bound through its first atom, and the names of all atoms
    after the two equivalent ends of the free diamine have been exchanged."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    AllChem.MMFFOptimizeMolecule(mol)
    x, unit = mol.GetConformer().GetPositions(), lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    near = [n.GetIdx() for n in mol.GetAtomWithIdx(0).GetNeighbors()]
    axis = -unit(unit(x[near] - x[0]).sum(0))  # the lone pair
    first = unit(np.cross(axis, x[near[0]] - x[0]))
    second, metal, places = np.cross(axis, first), x[0] + 2.05 * axis, []
    for turn in np.radians(range(0, 180, 10)):  # the square plane that is farthest from the ligand
        across = np.cos(turn) * first + np.sin(turn) * second
        chlorides = metal + 2.32 * np.array([axis, across, -across])
        places.append((np.linalg.norm(chlorides[:, None] - x, axis=2).min(), turn, chlorides))
    x = np.vstack([x, metal, max(places, key=lambda p: p[0])[2]])
    system = Complex(perceive([*(a.GetSymbol() for a in mol.GetAtoms()), "Pt", "Cl", "Cl", "Cl"], x, -1))
    plain = Chem.Mol(mol)
    Chem.RemoveStereochemistry(plain)
    last = max(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "N")
    names = next(m for m in plain.GetSubstructMatches(plain, uniquify=False) if m[0] == last)
    return system, np.array([*names, *range(len(names), len(x))])


# Reading -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, smiles",
    [
        ("cisplatin", "[NH3+][Pt-2]([NH3+])(Cl)Cl"),
        # Imido and alkylidene ligands have multiple bonds to the metal, alkoxides do not.
        ("HUJMUU", "Cc1cccc(C)c1N=[Mo](=CC(C)(C)c1ccccc1)(OC(C)(C)C)OC(C)(C)C"),
        # A carbene next to N and O has a single bond to the metal and can turn.
        ("KABKOO", "COc1cccc2o[c+]([W-](=C=O)(=C=O)(=C=O)(=C=O)=C=O)n(C)c12"),
        ("XIYHIX", "Nc1cccc[n+]1[Ni-2](Cl)(Cl)Cl"),
        ("KESTOU", "CC(C)=[N+]1NC(N)=[S+][Zn-2]1(N=C=S)N=C=S"),
        ("YESTOJ", "I[Zn-2](I)([n+]1cc[nH]c1)[n+]1cc[nH]c1"),
        # The atom between two donors is near the metal without being bound to it.
        ("METLAY", "C#CC1=[O+][Zn-4]2([NH3+])([NH3+])(O1)OC(C#C)=[O+]2"),
        ("UWIJAO", "O=[N+]1O[Zn-4]([OH2+])([OH2+])([OH2+])([n+]2ccn3c4nccn4c4nccn4c32)O1"),
        ("TUTJUN", "CCOP1(OCC)=[S+][W-2](=C=O)(=C=O)(=C=O)(=C=O)S1"),
    ],
)
def test_bonds_and_charges_come_from_the_geometry(name, smiles):
    mol = setup(name)[0].mol
    assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == Chem.CanonSmiles(smiles)
    assert Chem.GetFormalCharge(mol) == CHARGES.get(name, 0)


def test_reading_works_in_a_worker_process():
    """The solver behind the Lewis structures waits forever if it ran before the fork."""
    load_complex(path("HUJMUU"))  # large enough for the solver to start its threads
    worker = multiprocessing.get_context("fork").Process(target=load_complex, args=(path("HUJMUU"),))
    worker.start()
    worker.join(30)
    code = worker.exitcode
    worker.kill()
    assert code == 0


def test_the_program_says_what_it_has_read():
    text = described(load_complex(path("HUJMUU")))
    assert text.startswith("Mo1 is bound to ") and text.count("(double bond)") == 2
    assert text.count("O") == 2 and "Warning" not in text


@pytest.mark.parametrize("metal, donors, warns", [("Ni", 6, True), ("Ni", 4, False), ("Zn", 6, False)])
def test_nickel_with_six_donors_is_rarely_a_closed_shell(metal, donors, warns):
    mol = Chem.MolFromSmiles(f"[{metal}-{donors}]" + "([NH3+])" * donors)
    text = described(mol)
    assert text.startswith(f"{metal}1 is bound to N2, N3") and ("two unpaired electrons" in text) == warns


def test_input_that_cannot_be_searched(tmp_path):
    with pytest.raises(ValueError, match="neighbouring atoms"):  # a side-on ligand
        Complex(load_complex(path("HIVCOH"), -1))
    with pytest.raises(ValueError, match="Check --charge"):
        load_complex(path("XIYHIX"), 0)
    elements, x = read_xyz(path("YESTOJ"))
    with pytest.raises(ValueError, match="one connected complex"):
        perceive([*elements, "O", "H", "H"], np.concatenate([x, [[30, 0, 0], [30.8, 0.6, 0], [30.8, -0.6, 0]]]))
    with pytest.raises(ValueError, match="no metal"):
        perceive(["O", "H", "H"], np.array([[0, 0, 0], [0.8, 0.6, 0], [0.8, -0.6, 0]]))
    file = tmp_path / "broken.xyz"
    file.write_text("3\n\nO 0 0 0\nH 0 0 1\n")
    with pytest.raises(ValueError, match="incomplete"):
        read_xyz(file)
    file.write_text("no number\n")
    with pytest.raises(ValueError, match="not an XYZ file"):
        read_xyz(file)


def test_files_with_several_structures(tmp_path):
    system, file = setup("YESTOJ")[0], tmp_path / "all.xyz"
    x = system.reference
    write_structures(file, system.elements, [x, x + 1], ["first", "second one"])
    file.write_text(file.read_text() + "\n\n")
    elements, structures, comments = read_xyz(file, every=True)
    assert elements == system.elements and comments == ["first", "second one"]
    assert np.allclose(structures, [x, x + 1], atol=1e-7)
    assert np.allclose(read_xyz(file)[1], x, atol=1e-7)


@pytest.mark.parametrize("fluorine, bound", [((1.527, 2.042, 0), False), ((1.394, 1.830, 0), True)])
def test_long_contact_of_a_halogen_on_carbon_is_no_bond(fluorine, bound):
    x = np.array([(0, 0, 0), (1.9, 0, 0), (2.6, 1.2, 0), fluorine], dtype=float)  # 2.55 or 2.30 A
    bonds = connect(["W", "O", "C", "F"], x)
    assert bonds == [(0, 1), *([(0, 3)] if bound else []), (1, 2), (2, 3)]


def chelate(metal, donor, middle, ends, near=2.1, bond=1.27, span=1.09, up=0.0):
    """Two donors at a metal, the atom between them and what else this atom is bound to."""
    a, b = np.sqrt(near**2 - span**2), np.sqrt(bond**2 - span**2)
    ends = [np.array([np.cos(np.radians(k)), 0, np.sin(np.radians(k))]) * 1.5 for k in ends]
    x = np.array([(0, span, 0), (0, -span, 0), (b, 0, 0), *((b, 0, 0) + end for end in ends)])
    folded = Rotation.from_euler("y", up, degrees=True).apply(x)  # about the axis through the donors
    return [metal, donor, donor, middle, *["C"] * len(ends)], np.concatenate([[(-a, 0, 0)], folded])


@pytest.mark.parametrize(
    "atoms, bound",
    [
        (chelate("Zn", "O", "C", [0], near=2.0), {1, 2}),  # a carboxylate
        (chelate("Zn", "O", "C", [0], near=2.0, up=30), {1, 2}),  # the metal is 24 degrees up
        (chelate("Cd", "O", "N", [0], near=2.2), {1, 2}),  # a nitrate
        (chelate("Cd", "O", "N", [0], near=2.2, up=50), {1, 2}),  # the metal is 38 degrees up
        (chelate("Zr", "C", "C", [0], bond=1.4, near=2.35, span=1.2, up=50), {1, 2, 3}),  # an allyl ligand
        (chelate("Zr", "N", "C", [0], bond=1.33, near=2.2, up=75), {1, 2, 3}),  # bound through all three
        (chelate("Zr", "N", "N", [0], bond=1.33, near=2.2, up=75), {1, 2, 3}),
        (chelate("Ni", "S", "P", [55, -55], bond=2.02, near=2.2, span=1.65), {1, 2}),
    ],
)
def test_the_atom_between_two_donors_is_not_bound(atoms, bound):
    elements, x = atoms
    assert {j for i, j in connect(elements, x) if i == 0} == bound


def test_side_on_ligands_and_clusters_keep_their_bonds():
    # The nitrogen atom of a hydroxylamide is a pyramid. Only flat atoms have no room at their sides.
    x = np.array([(-2.07, 0, 0), (0, 0, 0), (-0.64, 1.25, 0), (0.91, -0.15, 1.14), (0.91, -0.15, -1.14)])
    assert connect(["Ti", "N", "O", "C", "C"], x) == [(0, 1), (0, 2), (1, 2), (1, 3), (1, 4)]
    # An icosahedron of a metal and a dicarbollide ligand, which binds through a face of five atoms
    golden = (1 + 5**0.5) / 2
    x = np.array([np.roll((0, i, j * golden), k) for k in range(3) for i in (1, -1) for j in (1, -1)])
    x = 0.89 * x[np.argsort(np.linalg.norm(x - x[0], axis=1))]
    x[0] *= 1.35
    near = np.linalg.norm(x[1:6] - x[1], axis=1).argsort()[1]
    elements = ["Fe", *("C" if k in (0, near) else "B" for k in range(11))]
    assert [j for i, j in connect(elements, x) if i == 0] == [1, 2, 3, 4, 5]


def test_atoms_with_four_neighbours_at_a_metal():
    """Phosphorus and silicon can bind it as the fifth neighbour, but carbon and sulfur cannot."""
    a, b = np.cos(np.radians(70.5)), np.sin(np.radians(70.5))
    turns = [(np.cos(k), np.sin(k)) for k in np.radians([0, 120, 240])]
    around = np.array([(1, 0, 0), *((-a, b * c, b * s) for c, s in turns)])

    def bound(metal, length, middle, ends, distances):
        """The first neighbour is opposite to the metal, the others are close to it."""
        ends_x = np.reshape(distances, (-1, 1)) * around
        x = np.concatenate([[(-length, 0, 0), (-length, 2.1, 0), (0, 0, 0)], ends_x])
        found = connect([metal, "N", middle, *ends], x)
        return {j for i, j in found if i == 0} - {1}

    assert bound("Ir", 2.3, "P", "CCCC", 1.85) == {2}  # a phosphoranide
    assert bound("Fe", 2.3, "Si", "CCCC", 1.9) == {2}
    assert bound("Ag", 2.5, "S", "COOO", 1.47) == {4, 5, 6}  # nearer than the donors of this sulfonate
    assert bound("Y", 2.85, "C", "HNHH", [1.09, 1.47, 1.09, 1.09]) == {4}  # a methyl group of an amine


def test_atoms_across_a_small_ring_are_not_bound():
    # The phosphorus atoms of a diphosphinoamine are 2.6 A apart, those of a diphosphane 2.2 A.
    for length, height, bonds in ((2.6, 1.10, 2), (2.2, 1.30, 3)):
        x = np.array([(0, length / 2, 0), (0, -length / 2, 0), (height, 0, 0)])
        assert len(connect(["P", "P", "N"], x)) == bonds
    # The silicon atom of an amidinato silylene and the carbon atom opposite to it
    x = np.array([(0, 0, 0), (1.45, 1.09, 0), (1.45, -1.09, 0), (2.28, 0, 0)])
    assert connect(["Si", "N", "N", "C"], x) == [(0, 1), (0, 2), (1, 3), (2, 3)]
    # In a cluster of boron, bonds of this length are real.
    x = np.array([(0, 0.93, 0), (0, -0.93, 0), (1.45, 0, 0)])
    assert len(connect(["C", "C", "B"], x)) == 3 and len(connect(["B", "B", "B"], x)) == 3


@pytest.mark.parametrize(
    "elements, x",
    [
        (["Y", "N", "C", "C"], [(0, 0, 0), (2.26, 0, 0), (2.41, 1.34, 0), (1.70, 2.55, 0)]),
        (["Y", "N", "C", "S"], [(0, 0, 0), (2.26, 0, 0), (2.32, 1.35, 0), (1.63, 2.93, 0)]),
    ],
)
def test_bonds_do_not_depend_on_the_order_of_the_atoms(elements, x):
    """An atom loses its contact to the metal together with the neighbour that brings it there."""
    for order in permutations(range(4)):
        found = connect([elements[k] for k in order], np.array([x[k] for k in order], dtype=float))
        assert {frozenset(order[k] for k in pair) for pair in found} == {
            frozenset(pair) for pair in ((0, 1), (1, 2), (2, 3))
        }


# Structures ----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", [*NAMES, *CHELATES])
def test_input_and_random_structures_are_valid(name):
    system, identity = setup(name)
    assert system.validated(system.reference) == ""
    found = [system.embed(seed) for seed in range(1, 5)]
    found = [system.tidy(x) for x in found if x is not None]
    assert len(found) >= 3
    assert [system.validated(x) for x in found] == [""] * len(found)
    # What the clean-up holds does not drift if it is repeated.
    again = system.tidy(system.tidy(found[0]))
    turn = np.degrees(np.abs(system.angles(again) - system.angles(found[0])))
    assert (np.minimum(turn, 360 - turn) < 20).all() and system.validated(again) == ""


def test_hydrogen_bonds_survive_the_force_field(monkeypatch):
    """UFF has none and pushes them open."""
    system, _ = setup("HEKHUA")
    x = system.reference
    bonds = [system.bridges[k] for k, _ in system.bridged(x)]
    assert sorted(system.elements[a] for *_, a in bonds) == ["Cl", "O"]
    length = lambda y: np.array([np.linalg.norm(y[h] - y[a]) for h, _, a in bonds])
    for clean in (lambda: system.tidy(x, 10.0, steps=1000), lambda: system.relax(x, 2000).x):
        assert (length(clean()) < length(x) + 0.02).all()
    # A contact that is a little longer closes, another one stays as it is.
    h, d, a = bonds[int(length(x).argmin())]
    away = (x[h] - x[a]) / np.linalg.norm(x[h] - x[a])
    for further, seen in ((0.5, True), (1.2, False)):
        y = x.copy()
        y[a] -= further * away
        assert (a in [system.bridges[k][2] for k, _ in system.bridged(y)]) == seen
    monkeypatch.setattr(Complex, "bridged", lambda self, x: [])
    assert (length(system.relax(x, 2000).x) > length(x) + 0.5).all()


@pytest.mark.parametrize("name", ["HEKHUA", "AQAHUY", "HUJMUU", "JOMNUW", "KESTOU", "XIYHIX"])
def test_clean_up_keeps_bond_lengths(name):
    """Otherwise the start of an optimization is far above the minimum."""
    system, _ = setup(name)
    x, bonds = system.reference, np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in system.mol.GetBonds()])
    length = lambda y: np.linalg.norm(y[bonds[:, 0]] - y[bonds[:, 1]], axis=1)
    assert np.abs(length(system.adapted(x).tidy(x)) - length(x)).max() < 0.03


def test_gentle_preparation(monkeypatch):
    """A proposal without clashes stays as it is. Otherwise only the clashing groups move."""
    system, _ = setup("AQAHUY")
    system = system.adapted(system.reference)
    monkeypatch.setitem(explore._worker, "system", system)
    x = system.reference
    assert not system.crowded(x) and system.parted(x) is x
    assert explore._settle(("copy", x, explore.HELD))[0] is x
    crowded, solved, valid = 0, 0, 0
    for q in range(len(system.q)):
        for turn in np.radians(range(30, 360, 30)):
            y = system.rotate(x, np.eye(len(system.q))[q] * turn)
            if not system.crowded(y):
                continue
            crowded += 1
            valid += system.validated(system.tidy(y)) == ""
            z = system.parted(y)
            if system.crowded(z):  # UFF has to help
                continue
            solved += 1
            off = np.abs(wrap(system.angles(z) - system.angles(y)))
            assert np.degrees(off).max() < 12
    assert crowded > 15 and solved > 2  # 9, 7 and 4 of 19 in three versions of RDKit
    assert valid > 14  # 17 and 16. Without the soft repulsion, UFF tears bonds in 8 of these 19.


def test_copies_of_a_minimum_keep_its_bond_lengths(monkeypatch):
    """Those of UFF are others. This would spoil the starts that UFF relaxes."""
    system, _ = setup("AQAHUY")
    monkeypatch.setitem(explore._worker, "system", system)
    x, shift = system.reference, np.zeros_like(system.reference)
    metal, donor = next((m, d) for m, donors in system.metals.items() for d in donors if system.elements[d] == "I")
    shift[donor] = 0.1 * (x[donor] - x[metal]) / np.linalg.norm(x[donor] - x[metal])
    length = lambda y: np.linalg.norm(y[donor] - y[metal])
    ends = [length(explore._settle((how, x + shift, explore.FREE))[0]) for how in ("copy", "move")]
    assert ends == pytest.approx([length(x) + 0.1, length(x)], abs=0.03)


def test_hydrogen_atoms_may_come_close_to_a_metal():
    """Many conformers of palladium and nickel complexes have agostic contacts of 1.8 to 2.0 angstrom."""
    system, _ = setup("HEKHUA")
    metal = next(iter(system.metals))
    pairs = [
        p for p, (i, j) in enumerate(zip(system.i, system.j))
        if metal in (i, j) and system.touching[p] and "H" in (system.elements[i], system.elements[j])
    ]  # fmt: skip
    assert pairs and (0.62 * system.touching[pairs] < 1.5).all()


def bent(places, degrees):
    """Directions of four donors after the second half has turned against the first."""
    turn = np.radians(degrees)
    x, y, z = places[2:].T
    second = [x, y * np.cos(turn) - z * np.sin(turn), y * np.sin(turn) + z * np.cos(turn)]
    return np.vstack([places[:2], np.transpose(second)])


def test_a_distorted_sphere_is_not_another_one():
    """A square can twist until it is a tetrahedron. Beyond, another arrangement fits better."""
    system, _ = setup("cisplatin")
    donors, x = system.metals[0], system.reference
    corner = np.array([[1, 1, 0], [1, -1, 0], [-1, -1, 0], [-1, 1, 0]]) / 2**0.5
    order = sorted(donors, key=lambda d: system.elements[d])  # chlorine first
    system = Complex(system.at(x))
    for degrees, issue in ((0, ""), (50, ""), (85, ""), (95, "coordination"), (180, "coordination")):
        places = {}
        for k, angle in (("input", 0), ("now", degrees)):
            y = x.copy()
            y[order] = y[0] + 2.2 * bent(corner, angle)
            places[k] = y
        system.given = places["input"]
        system._places_of.clear()
        assert system._changed(places["now"]) == issue, degrees


def test_places_at_the_metal_are_kept():
    system, _ = setup("cisplatin")
    n, cl = ([i for i in system.metals[0] if system.elements[i] == e] for e in ("N", "Cl"))
    trans = swapped(system, system.reference, 0, n[0], cl[0])
    assert system.check(system.reference) == ""
    assert system.check(trans) == "coordination"


def accepted(metal, given, places, chlorine):
    """Is a complex MCl2(NH3)n with its chlorine atoms in these two places a conformer of the input?

    The input has them in the first two of the given places. The other ligands can have any numbers.
    """

    def ligands(places):
        elements, x = [metal], [np.zeros(3)]
        for k, place in enumerate(places):
            axis = place / np.linalg.norm(place)
            elements.append("Cl" if k < 2 else "N")
            x.append((2.3 if k < 2 else 2.05) * axis)
            side = np.cross(axis, [0.3, 0.5, 0.8])
            side /= np.linalg.norm(side)
            for turn in (0, 120, 240) if k > 1 else ():
                elements.append("H")
                x.append(2.38 * axis + 0.96 * Rotation.from_rotvec(np.radians(turn) * axis).apply(side))
        return elements, np.array(x)

    system = Complex(perceive(*ligands(given)))
    rest = [k for k in range(len(places)) if k not in chlorine]
    return any(not system.validated(ligands(places[[*chlorine, *order]])[1]) for order in permutations(rest))


def test_isomers_with_six_donors():
    """An octahedron may twist as far as a prism, which has three isomers of its own."""

    def triangles(twist):
        """Two triangles above each other. They form a prism at 0 degrees and an octahedron at 60."""
        turns = np.radians([0, 120, 240])
        rows = [[np.cos(t), np.sin(t), 0.75] for t in turns]
        return np.array(rows + [[np.cos(t), np.sin(t), -0.75] for t in turns + np.radians(twist)])

    beside, above, across = (0, 1), (0, 3), (0, 4)  # in an octahedron the first two are cis and the last trans
    for given, twist, found in (
        (60, 60, {beside, above}),
        (60, 25, {beside, above}),
        (35, 60, {beside, above}),
        (26, 26, {beside, above}),  # closer to a prism, but an exchange hardly moves the donors
        (0, 1, {beside}),
        (0, 25, {beside}),
        (20, 60, {beside}),
    ):
        pairs = {p for p in (beside, above, across) if accepted("Mo", triangles(given), triangles(twist), p)}
        assert pairs == found, (given, twist)


def test_isomers_with_four_donors():
    """At a metal with eight d electrons, cis and trans also differ if the input is closer to a tetrahedron."""

    def flattened(degrees):
        """Two pairs of opposite places with this angle: 109.5 degrees in a tetrahedron, 180 in a square."""
        s, c = np.sin(np.radians(degrees / 2)), np.cos(np.radians(degrees / 2))
        return np.array([[s, 0, c], [-s, 0, c], [0, s, -c], [0, -s, -c]])

    opposite, beside = (0, 1), (0, 2)
    for metal, given, found in (
        ("Ni", 175, {opposite}),
        ("Ni", 140, {opposite}),
        ("Ni", 125, {opposite}),
        ("Ni", 112, {opposite, beside}),  # almost a tetrahedron
        ("Ti", 160, {opposite}),
        ("Ti", 140, {opposite, beside}),
    ):
        for degrees in (112, 140, 175):
            pairs = {p for p in (opposite, beside) if accepted(metal, flattened(given), flattened(degrees), p)}
            assert pairs == found, (metal, given, degrees)


def test_metals_with_eight_d_electrons():
    """CO, isocyanides and carbenes are neutral ligands, although their Lewis structure has a double bond."""
    number = {"cisplatin": 8, "DEMCEH": 8, "XIYHIX": 8, "KABKOO": 6, "JOMNUW": 6, "LEYCUN": 0, "KESTOU": 10}
    for name, electrons in number.items():
        system, _ = setup(name)
        assert [system._d_electrons(metal) for metal in system.metals] == [electrons], name


@pytest.mark.parametrize("name", ["HEKHUA", "HUJMUU", "JOMNUW"])
def test_sides_of_rings_can_be_compared_one_by_one(name):
    """The short way for complexes with several triphenylphosphines, where a full list is too long."""
    system, full = setup(name)
    short = ComplexIdentity(system, max_maps=len(full._proper) - 1)
    assert len(short._proper) * 2 ** len(short.exchanges) == len(full._proper) and short.exchanges
    keep, rng = np.array(full._keep), np.random.default_rng(3)
    shapes = [system.reference, *filter(lambda x: x is not None, map(system.embed, range(1, 4)))]
    same = []
    filters = DistanceIndex(short), DistanceIndex(full)
    for number, x in enumerate(shapes):
        for index in filters:
            index.add(x)
        assert short.degeneracy(x) == full.degeneracy(x)
        for maps, sign in ((full._proper, 1), (full._improper, -1)):
            for noise in (0.02, 0.12, 0.3):
                y = np.array(x)
                y[keep] = sign * y[keep[maps[rng.integers(len(maps))]]]
                y = y @ np.linalg.qr(rng.normal(size=(3, 3)))[0] + rng.normal(0, noise, y.shape)
                same.append(full.equivalent(x, y))
                assert short.equivalent(x, y) == same[-1]
                assert not same[-1] or all(number in f.candidates(y, number + 1) for f in filters)
        for y in shapes:
            assert short.equivalent(x, y) == full.equivalent(x, y)
    assert len(set(same)) == 2
    with pytest.raises(ValueError, match="equivalent ways"):
        ComplexIdentity(system, max_maps=len(short._proper) - 1)


@pytest.mark.parametrize(
    "smiles, i, j, number",
    [
        ("CCc1cc(C)cc(C)c1", 0, 1, 1),
        ("CCc1cc(C)cc(C(F)(F)F)c1", 0, 1, 0),  # both are a carbon atom with three ends
        ("CCc1cc(C)cc(C(C)(C)C)c1", 0, 1, 0),
        ("c1ccccc1C", 5, 6, 1),  # turns about its bond to the metal
        ("c1cc(C)cc(C)c1O", 7, 8, 0),
    ],
)
def test_sides_of_rings_are_equal(smiles, i, j, number):
    system, identity = mercury(smiles, i, j)
    rings = identity._symmetric_rings(system.mol)
    assert len(rings) == number
    donors = {d for own in system.metals.values() for d in own}
    assert not donors & {atom for pairs in rings for pair in pairs for atom in pair}


def test_ends_of_groups_are_told_apart():
    """The ends of CH3, CF3 and C(CH3)3 are not compared, but these groups differ from each other."""
    system, identity = mercury("COC(C)(C(F)(F)F)C(F)(F)F", 0, 1)
    x = system.reference
    around = [turned(system, x, 1, 2, angle) for angle in (120, 240)]
    methyl = [c for c, ends in system.caps.items() if system.elements[ends[0]] == "F"]
    assert len(methyl) == 2 and not any(identity.equivalent(x, y) for y in around)
    for centre in methyl:
        assert identity.equivalent(x, turned(system, x, 2, centre, 60))
    # Methyl and tert-butyl on mercury: both are a carbon atom with three ends.
    system, identity = mercury("CC(C)(C)C", 0, 1)
    metal = len(system.elements) - 1
    assert len(identity._keep) == 3
    assert all(order[0] == 0 and order[1] == 1 for order, _ in identity.orders([0, 1, metal]))


def test_bond_orders_after_another_use_of_the_solver():
    """It keeps the number of threads of its first use and refuses any other."""
    code = (
        "import numpy as np, sys\n"
        "from scipy.optimize import Bounds, LinearConstraint, milp\n"
        "from PyConSolv.ensemble.complexes import load_complex\n"
        "a, c = np.random.default_rng(1).random((20, 40)), -np.random.default_rng(2).random(40)\n"
        "limits = LinearConstraint(a, -np.inf, 5)\n"
        "assert milp(c, integrality=np.ones(40), bounds=Bounds(0, 1), constraints=limits).success\n"
        "print(load_complex(sys.argv[1]).GetNumBonds())\n"
    )
    run = subprocess.run([sys.executable, "-c", code, path("HEKHUA")], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert int(run.stdout.split()[-1]) == setup("HEKHUA")[0].mol.GetNumBonds()


def test_hydrogen_on_carbon_gives_no_mark():
    """It is not compared, so with it in the fingerprint no other numbering could be found."""
    system, identity = mercury("CC(=C)C", 1, 3)
    ((*_, end),) = [q for q, fold in zip(system.torsions_held, system.fold) if fold == 2]
    assert system.elements[end] == "H" and end not in system.compared
    assert len(Numberings(system, identity).orders) == 2  # itself and its mirror image


def test_equivalent_ligands_can_change_places():
    """Two chlorides, or two different ligands opposite to each other, only exchange their names."""
    system, identity = setup("HEKHUA")
    ((metal, (one, other, near, far)),) = system.metals.items()
    assert [system.elements[i] for i in (one, other, near, far)] == ["Cl", "Cl", "N", "N"]
    x = system.reference
    opposite, beside = (near, far) if np.linalg.norm(x[one] - x[near]) > 4 else (far, near)
    names = np.arange(len(x))
    names[[one, other]] = other, one
    trans, cis = (swapped(system, x, metal, one, d) for d in (opposite, beside))
    # The first one is the same compound, with the names of the two chlorides exchanged.
    assert system.validated(trans[names]) == system.validated(x[names]) == "coordination"
    assert system.validated(identity.relabelled(trans[names])) == ""
    assert identity.equivalent(identity.relabelled(x[names]), x)
    assert system.validated(cis) == "coordination" and identity.relabelled(cis) is None
    assert identity.widened() is identity  # all equivalent atoms are bound


@pytest.mark.parametrize(
    "smiles, sign, same",
    [
        ("NCCN", 1, True),
        ("NCCN", -1, True),
        ("N[C@@H](C)[C@H](C)N", 1, True),
        # The mirror image of a chiral ligand. The two ends of the meso form are mirror images as well.
        ("N[C@@H](C)[C@H](C)N", -1, False),
        ("N[C@@H](C)[C@@H](C)N", -1, False),
    ],
)
def test_a_free_arm_can_replace_an_equivalent_one(smiles, sign, same):
    """The search does not know this at a metal that cannot rearrange, but the DFT stage does."""
    system, names = one_armed(smiles)
    identity, x = ComplexIdentity(system), system.reference
    ((metal, (bound, *_)),) = system.metals.items()
    assert system.fixed == {metal} and bound == 0 and system.validated(x) == ""
    y = x[names] * [1.0, 1.0, sign]  # what is left if the other end binds
    assert np.linalg.norm(y[names[0]] - y[metal]) < 2.1 and np.linalg.norm(y[0] - y[metal]) > 3
    assert system.validated(y) == "bond" and identity.relabelled(y) is None
    found = identity.widened().relabelled(y)
    assert (found is not None) == same
    if same:
        assert system.validated(found) == "" and identity.equivalent(found, x)


def test_which_equivalent_atom_is_bound_does_not_matter():
    """Around a metal that can rearrange, the names of equivalent donors say nothing."""
    for name, element in (("YESTOJ", "I"), ("AQAHUY", None)):
        system, identity = setup(name)
        ((metal, donors),) = system.metals.items()
        for order, sign in identity.orders(donors):
            assert {int(i) for i in order[donors]} == set(donors)
        if element:
            a, b = (d for d in donors if system.elements[d] == element)
            names = np.arange(len(system.elements))
            names[[a, b]] = b, a
            assert identity.equivalent(system.reference, system.reference[names])


def test_labile_metals_may_rearrange():
    """Donors around zinc change places easily, those around platinum do not."""
    system, _ = setup("YESTOJ")
    ((metal, donors),) = system.metals.items()
    n, iodide = ([i for i in donors if system.elements[i] == e] for e in ("N", "I"))
    assert system.elements[metal] == "Zn" and not system.fixed
    assert setup("cisplatin")[0].fixed == {0}
    other = system.tidy(swapped(system, system.reference, metal, n[0], iodide[0]))
    assert system.validated(other) == ""
    # The clean-up keeps the new arrangement instead of going back to that of the input.
    angle = lambda x, a, b: np.degrees(
        np.arccos((x[a] - x[metal]) @ (x[b] - x[metal]) / np.prod([np.linalg.norm(x[i] - x[metal]) for i in (a, b)]))
    )
    wide = system.reference.copy()
    wide[iodide[0]] = turned_away(wide, metal, iodide[0], iodide[1], 25)
    assert abs(angle(system.tidy(wide), *iodide) - angle(wide, *iodide)) < 5


@pytest.mark.parametrize("name, ligands", [("YESTOJ", 4), ("AQAHUY", 3)])
def test_ligands_move_around_labile_metals(name, ligands):
    system, identity = setup(name)
    assert system.sphere_freedom == len(system.ligands) - 1 == ligands - 1
    rng, x = np.random.default_rng(6), system.reference
    bonds = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in system.mol.GetBonds()]).T
    length = lambda x: np.linalg.norm(x[bonds[0]] - x[bonds[1]], axis=1)
    sphere = lambda x: np.degrees(system._places(x)[: len(system.pairs)])
    moved = [system.rearranged(x, rng) for _ in range(20)]
    assert np.allclose([length(y) for y in moved], length(x))  # whole ligands move
    good = [y for y in map(system.tidy, moved) if y is not None and system.validated(y) == ""]
    assert len(good) > 15
    assert np.median([abs(sphere(y) - sphere(x)).max() for y in good]) > 15
    # An odd seed gives the ligands new places, an even one keeps those of the input.
    even, odd = ([abs(sphere(system.embed(s)) - sphere(x)).max() for s in range(k, 20, 2)] for k in (2, 3))
    assert np.median(even) < 10 < 30 < np.median(odd)
    # The same structure with other names for equivalent atoms, or its mirror image, is recognized.
    numberings = Numberings(system, identity)
    assert {sign for _, sign in numberings.orders} == {1, -1}
    for y in good[:3]:
        y = numberings.canonical(y)
        known = numberings.fingerprints(y)
        for k in range(len(numberings.orders)):
            other = system.fingerprint(numberings.copy(y, k))
            gap = np.abs(np.angle(np.exp(1j * (known - other)))).max(axis=1)
            assert gap.min() < 1e-6 and identity.equivalent(y, numberings.copy(y, k))


def tetrahedral(*ligands):
    """A zinc complex of these ligands, given as SMILES that begin with the donor and its distance."""
    elements, blocks = ["Zn"], [np.zeros((1, 3))]
    corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 3**0.5
    for corner, (smiles, length) in zip(corners, ligands):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=2)
        x = mol.GetConformer().GetPositions()
        x -= x[0]
        if len(x) > 1:
            middle = x[[n.GetIdx() for n in mol.GetAtomWithIdx(0).GetNeighbors()]].mean(0)
            axis = middle / np.linalg.norm(middle) + corner
            x = x @ (2 * np.outer(axis, axis) / (axis @ axis) - np.eye(3))  # now it points outwards
        blocks.append(x + corner * length)
        elements += [a.GetSymbol() for a in mol.GetAtoms()]
    system = Complex(perceive(elements, np.vstack(blocks)))
    return system, ComplexIdentity(system)


def test_hydrogens_of_water_and_alcohol_donors():
    system, identity = tetrahedral(("O", 2.0), ("OC", 2.0), ("[Cl-]", 2.25), ("[Cl-]", 2.25))
    change = lambda x, y: np.abs(np.angle(np.exp(1j * (system.fingerprint(y) - system.fingerprint(x))))).max()
    ((metal, (water, alcohol, *_)),) = system.metals.items()
    x = system.reference
    first, second = (n for n in system._near(water) if n != metal)
    # Water turns about its bond to the metal.
    assert {metal, water} in [set(q[1:3]) for q in system.q]
    y = turned(system, x, metal, water, 90)
    assert not identity.equivalent(x, y) and change(x, y) > 1
    # Its two hydrogens are the same.
    names = np.arange(len(x))
    names[[first, second]] = second, first
    assert identity.equivalent(x, x[names])
    # The hydrogen of the alcohol can be on either side of the plane of zinc, oxygen and carbon. This
    # plane must not be a mirror plane of the complex.
    x = turned(system, x, metal, alcohol, 40)
    hydrogen, carbon = (next(n for n in system._near(alcohol) if system.elements[n] == e) for e in "HC")
    assert (hydrogen, alcohol) in [mark[:2] for mark in system.bent]
    normal = np.cross(x[metal] - x[alcohol], x[carbon] - x[alcohol])
    normal /= np.linalg.norm(normal)
    sides = [x.copy() for _ in range(2)]
    for y, height in zip(sides, (0.5, -0.5)):
        y[hydrogen] += (height - (x[hydrogen] - x[alcohol]) @ normal) * normal
    assert change(*sides) > 0.5 and not identity.equivalent(*sides)


def test_flat_chelate_rings_fold():
    """A ring of a metal and a conjugated ligand folds along the line between the two donors."""
    system, identity = setup("JOMNUW")
    ((metal, donors),) = system.metals.items()
    for part in system.folds:
        inside, *_, ends = part
        first, last = (end[0] for end in ends)
        assert {first, last} <= set(donors) and not {metal, *donors} & set(inside)
    lengths = lambda x: [np.linalg.norm(x[b.GetBeginAtomIdx()] - x[b.GetEndAtomIdx()]) for b in system.mol.GetBonds()]
    x = system.reference
    for angle in (30, -30):
        y = system.crank(x, system.folds[0], np.radians(angle))
        assert np.allclose(lengths(x), lengths(y)) and not identity.equivalent(x, y)
        assert np.abs(np.angle(np.exp(1j * (system.fingerprint(y) - system.fingerprint(x))))).max() > 0.4


def test_free_donor_atoms_may_bind():
    system, _ = setup("AQAHUY")
    contacts = explore.Contacts(system)
    ((metal, donors),) = system.metals.items()
    free = {i: high for i, m, low, high in system.arms if m == metal}
    assert {system.elements[i] for i in free} == {"N", "S"} and not set(free) & set(donors)
    bound = 0
    for seed in range(20):
        x = contacts.propose(np.random.default_rng(seed))
        x = None if x is None else system.tidy(x)
        if x is None or system.validated(x):
            continue
        near = [i for i, high in free.items() if np.linalg.norm(x[i] - x[metal]) < high + 0.1]
        bound += bool(near)
        # The optimizer gets their distance as a coordinate.
        assert set(near) <= {b for a, b in system.internal(x / BOHR).contacts if a == metal}
    assert bound > 1
    assert Organic(Chem.AddHs(Chem.MolFromSmiles("OCCO"))).arms == []


def test_proposals_take_over_the_shape_of_a_minimum():
    system, _ = setup("HUJMUU")
    before, longer = system.reference.copy(), 0.98 * system.reference
    bonds = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in system.mol.GetBonds()]).T
    length = lambda x: np.linalg.norm(x[bonds[0]] - x[bonds[1]], axis=1)
    adapted = system.adapted(longer)
    error, plain = (
        np.abs(length(s.tidy(s.embed(3), steps=1000)) - length(longer)).mean() for s in (adapted, system)
    )
    assert error < 0.4 * plain and error < 0.015
    # The checks still compare with the input, and the original is unchanged.
    assert (system.reference == before).all() and system.shape == ([], [])
    assert (adapted.given == before).all() and adapted.validated(before) == ""


def test_alkylidene_keeps_its_orientation():
    system, _ = setup("HUJMUU")
    ((metal, donors),) = system.metals.items()
    (carbon,) = [d for d in donors if system.elements[d] == "C"]
    assert not any(set(q[1:3]) == {metal, carbon} for q in system.q)
    (held,) = system.orientations()
    assert held[0][1:3] == (metal, carbon) and held[2] == 0
    x = system.reference
    assert system.check(turned(system, x, metal, carbon, 20)) != "orientation"
    assert system.check(turned(system, x, metal, carbon, 180)) == "orientation"
    assert np.allclose(explicit.dihedrals(x, [held[0]]), held[1])


def test_bent_imido_ligand_has_no_fixed_orientation():
    """It has no syn and anti form. Its bend turns through a straight geometry."""
    first, _ = setup("HUJMUU")
    ((metal, donors),) = first.metals.items()
    nitrogen = next(d for d in donors if first.elements[d] == "N")
    (carbon,) = (n for n in first._near(nitrogen) if n != metal)
    assert not any({metal, nitrogen} == {*q[1:3]} for q in [*first.q, *first.torsions_held])  # straight

    def bent(degrees, about):
        x = first.reference
        axis = np.cross(x[metal] - x[nitrogen], x[carbon] - x[nitrogen])
        axis = Rotation.from_rotvec(np.radians(about) * (x[nitrogen] - x[metal]) / np.linalg.norm(x[nitrogen] - x[metal])).apply(axis)
        turn, atoms, y = Rotation.from_rotvec(np.radians(degrees) * axis / np.linalg.norm(axis)), side(first.mol, metal, nitrogen), x.copy()
        y[atoms] = turn.apply(x[atoms] - x[nitrogen]) + x[nitrogen]
        return y

    system = Complex(perceive(first.elements, bent(-10, 0)))
    x = system.reference
    assert 155 < np.degrees(AllChem.GetAngleRad(system.at(x).GetConformer(), metal, nitrogen, carbon)) < 162
    assert len(system.torsions_held) == 1 and nitrogen not in system.torsions_held[0][1:3]  # the alkylidene
    (torsion,) = (q for q in system.q if {metal, nitrogen} == {*q[1:3]})
    y = turned(system, x, metal, nitrogen, 180)  # bent to the other side
    assert not system.validated(y)
    away = [np.degrees(explicit.dihedrals(z[None], [torsion]))[0, 0] for z in (x, y)]
    assert abs((away[1] - away[0]) % 360 - 180) < 1
    assert not ComplexIdentity(system).equivalent(x, y)
    assert np.abs(system.fingerprint(x) - system.fingerprint(y)).max() > 1  # so the search does not mix them up
    # Structures from distance geometry have it on all sides.
    seen = [np.degrees(explicit.dihedrals(z[None], [torsion]))[0, 0] for z in map(system.embed, range(2, 60, 2)) if z is not None]
    assert len(seen) > 10 and min(abs(np.exp(1j * np.radians(seen)).mean()), 1) < 0.8


def test_isocyanide_ligand_has_no_fixed_form():
    """Its double bond in the Lewis structure has no E and Z form. A bend can turn to any side."""
    system, _ = setup("DEMCEH")
    ((metal, donors),) = system.metals.items()
    (carbon,) = (d for d in donors if system.elements[d] == "C" and len(system._near(d)) == 2)
    (nitrogen,) = (n for n in system._near(carbon) if n != metal)
    (butyl,) = (n for n in system._near(nitrogen) if n != carbon)
    assert system.mol.GetBondBetweenAtoms(carbon, nitrogen).GetBondType() == Chem.BondType.DOUBLE
    assert not system.ez and not system.torsions_held
    assert not any({carbon, nitrogen} & {*q[1:3]} for q in system.q)  # straight

    def bent(x, centre, before, degrees):
        """Turn what follows the centre of a straight chain about an axis across it."""
        axis = np.cross(x[centre] - x[before], [0.3, 0.5, 0.8])
        turn = Rotation.from_rotvec(np.radians(degrees) * axis / np.linalg.norm(axis))
        y, atoms = x.copy(), side(system.mol, before, centre)
        y[atoms] = turn.apply(x[atoms] - x[centre]) + x[centre]
        return y

    for back in (-25, 25):  # to the same side or to the other one
        y = bent(bent(system.reference, carbon, metal, 25), nitrogen, carbon, back)
        other = Complex(perceive(system.elements, y))
        assert not other.ez and not other.torsions_held
        assert {frozenset((metal, carbon)), frozenset((carbon, nitrogen))} <= {frozenset(q[1:3]) for q in other.q}
        z = turned(other, y, carbon, nitrogen, 180)
        assert not other.validated(y) and not other.validated(z)
        assert np.abs(other.fingerprint(y) - other.fingerprint(z)).max() > 1  # so the search does not mix them up


def test_biaryl_in_a_chelate_ring_is_no_axis():
    """RDKit twists it as in the free ligand. All of these structures were discarded."""
    system, _ = setup("DEMCEH")
    found = [system.embed(seed, tries=2) for seed in range(8)]
    assert all(x is not None for x in found)
    assert [system.validated(system.tidy(x)) for x in found] == [""] * 8
    # Its two halves can turn past each other, even if the input is far from flat.
    ((i, j),) = system.mol.GetSubstructMatches(Chem.MolFromSmarts("[a]-[a]"))
    ligand, x, axis = Chem.RWMol(system.mol), system.reference, system.reference[j] - system.reference[i]
    ((metal, donors),) = system.metals.items()
    for donor in donors:
        ligand.RemoveBond(metal, donor)

    def twisted(degrees):
        y = x.copy()
        for atoms, sign in ((side(ligand, i, j), 0.5), (side(ligand, j, i), -0.5)):
            turn = Rotation.from_rotvec(np.radians(sign * degrees) * axis / np.linalg.norm(axis))
            y[atoms] = turn.apply(x[atoms] - x[i]) + x[i]
        return y

    system = Complex(perceive(system.elements, twisted(36)))
    assert not system.torsions_held and not system.validated(twisted(-36))


def test_metal_holds_ligands_in_an_unusual_form():
    """Here it is an ester in a chelate ring. RDKit prefers the usual form, so no structure was found."""
    system, _ = setup("HOBSEA")
    found = [system.embed(seed, tries=2) for seed in range(4)]
    assert all(x is not None for x in found)
    assert [system.validated(system.tidy(x)) for x in found] == [""] * 4


def test_axis_of_a_biaryl_ligand():
    """In a chelate ring of six atoms only four substituents stop it, as in QUINAP, in a larger one also three."""

    def without_methyl(system):
        """The complex after its last methyl group has become a hydrogen atom."""
        x, elements = system.reference.copy(), [*system.elements]
        hydrogens = lambda i: [n for n in system._near(i) if elements[n] == "H"]
        carbon = max(i for i, e in enumerate(elements) if e == "C" and len(hydrogens(i)) == 3)
        (ring,) = (n for n in system._near(carbon) if elements[n] != "H")
        bond, gone = x[carbon] - x[ring], hydrogens(carbon)
        x[carbon] = x[ring] + 1.08 * bond / np.linalg.norm(bond)
        elements[carbon] = "H"
        kept = [i for i in range(len(x)) if i not in gone]
        return Complex(perceive([elements[i] for i in kept], x[kept]))

    for name, three in (("quinap-model", ""), ("binap-model", "orientation")):
        system, _ = setup(name)
        for complex_, mirrored in ((system, "orientation"), (without_methyl(system), three)):
            assert complex_.validated(complex_.reference * [1, 1, -1]) == mirrored
            assert bool(complex_.torsions_held) == bool(mirrored)
            found = [complex_.embed(seed) for seed in range(4)]
            assert [complex_.validated(complex_.tidy(x)) for x in found] == [""] * 4


@pytest.mark.parametrize("bridge, length", [("F", 2.0), ("Cl", 2.35), ("Br", 2.5), ("I", 2.7)])
def test_halogen_atoms_with_two_neighbours(bridge, length):
    """Their angle is 180 degrees in UFF, for which RDKit divides by zero. No structure was accepted."""
    a, b = length * np.cos(np.radians(43)), length * np.sin(np.radians(43))
    x = [[a, 0, 0], [-a, 0, 0], [0, b, 0], [0, -b, 0]]
    x += [[i * (a + 1.1), 0, j * 1.9] for i in (1, -1) for j in (1, -1)]
    system = Complex(perceive(["Zn"] * 2 + [bridge] * 2 + ["Cl"] * 4, np.array(x), -2))
    assert [system.mol.GetAtomWithIdx(i).GetDegree() for i in (2, 3)] == [2, 2]
    assert [system.mol.GetAtomWithIdx(i).GetSymbol() for i in (2, 3)] == [bridge] * 2
    assert system.strain(system.reference) < 1000
    found = [system.reference, *(system.embed(seed) for seed in range(4))]
    assert [system.validated(system.tidy(x)) for x in found] == [""] * 5


def test_selenium_with_a_double_bond():
    """UFF has no type for it, so complexes of selenocyanate and selenophene, for example, were refused."""
    x = [[0.0, 0.0, 0.0], [1.95, 0.0, 0.0], [3.12, 0.0, 0.0], [4.86, 0.0, 0.0]]
    x += [[-0.75, 2.12 * np.cos(turn), 2.12 * np.sin(turn)] for turn in np.radians([0, 120, 240])]
    system = Complex(perceive(["Zn", "N", "C", "Se", "Cl", "Cl", "Cl"], np.array(x), -2))
    assert system.mol.GetBondBetweenAtoms(2, 3).GetBondType() == Chem.BondType.DOUBLE
    found = [system.reference, *(system.embed(seed) for seed in range(4))]
    assert [system.validated(system.tidy(y)) for y in found] == [""] * 5
    assert np.linalg.norm(system.tidy(system.reference) - system.reference, axis=1).max() < 0.1


def test_distorted_input_does_not_exclude_the_regular_arrangement():
    """One donor is 60 degrees out of the plane. The search discarded square minima of such a complex."""
    regular, _ = setup("cisplatin")
    x, elements = regular.reference, regular.elements
    ((metal, donors),) = regular.metals.items()
    angle = lambda a, b: np.degrees(np.arccos(np.dot(*(_ / np.linalg.norm(_) for _ in (x[a] - x[metal], x[b] - x[metal])))))
    moved = next(d for d in donors if elements[d] == "N")
    opposite = max((d for d in donors if d != moved), key=lambda d: angle(moved, d))
    beside, other = (d for d in donors if d not in (moved, opposite))
    axis, atoms = x[beside] - x[metal], side(regular.mol, metal, moved)

    def bent(degrees):
        z = x.copy()
        turn = Rotation.from_rotvec(np.radians(degrees) * axis / np.linalg.norm(axis))
        z[atoms] = turn.apply(x[atoms] - x[metal]) + x[metal]
        return z

    y = bent(60)
    distorted = Complex(perceive(elements, y, 0))
    assert distorted.fixed
    assert {distorted.validated(bent(degrees)) for degrees in (60, 40, 20, 0, -10, -20, -40, -60, -70)} == {""}
    for a, b in ((moved, beside), (moved, other)):
        if elements[a] != elements[b]:  # from cis to trans
            assert distorted.validated(swapped(regular, x, metal, a, b)) == "coordination"
            assert distorted.validated(swapped(distorted, y, metal, a, b)) == "coordination"


@pytest.mark.parametrize("name", ["LAVSOR", "KESTOU", "LEYCUN", "LIVJUZ", "HUJMUU", "KABKOO"])
def test_equivalent_numberings_of_the_input_are_valid(name, monkeypatch):
    """Also with the equal oxygen atoms of a nitrate or a double bond that is not flat."""
    monkeypatch.setattr(Complex, "usable", lambda self, orders, canonical: orders)  # leaves out the others
    system = Complex(load_complex(path(name)), new_bonds=False)
    numberings = Numberings(system, ComplexIdentity(system))
    x = numberings.canonical(system.reference)
    copies = [numberings.copy(x, k) for k in range(len(numberings.orders))]
    assert len(copies) > 1 and {system.validated(y) for y in copies} == {""}


def test_numberings_that_make_the_input_invalid_are_left_out(monkeypatch):
    """RDKit labels a carbon atom with two equal arms, which are not equal any more for this label."""
    system, identity = setup("JEBXEX")
    numberings = Numberings(system, identity)
    x = numberings.canonical(system.reference)
    copies = [numberings.copy(x, k) for k in range(len(numberings.orders))]
    assert {system.validated(y) for y in copies} == {""}
    assert len(numberings.which) == len(numberings.signs) == len(copies)
    monkeypatch.setattr(Complex, "usable", lambda self, orders, canonical: orders)
    assert len(Numberings(system, identity).orders) == 2 * len(copies)


@pytest.mark.parametrize("name, number", [("LEYCUN", 2), ("LIVJUZ", 1)])
def test_double_bonds_that_can_turn(name, number):
    """M-N=PR3 has no E and Z form. In the other complex, the double bond is twisted by 67 degrees."""
    system, _ = setup(name)
    bonds = sorted(map(sorted, system.turning))
    assert len(bonds) == number and not system.torsions_held and not system.ez
    rotors = {frozenset(q[1:3]): k for k, q in enumerate(system.q)}
    for bond in bonds:
        turned = np.eye(len(system.q))[rotors[frozenset(bond)]] * np.radians(100)
        assert system.validated(system.rotate(system.reference, turned)) in ("", "clash")


def test_equal_double_bonds_are_treated_alike():
    """Only one of the two is twisted beyond the limit. The ligands were not equal any more."""
    system, _ = setup("KIQDAT")
    first, second = system.torsions_held
    off = lambda x: np.degrees(np.arcsin(np.abs(np.sin(system._dihedrals(x, [first, second])))))
    assert off(system.reference) == pytest.approx([36, 20], abs=1)
    further = turned(system, system.reference, *first[1:3], -30)
    assert off(further) == pytest.approx([66, 20], abs=1)
    for x, held, turning in ((system.reference, 2, 0), (further, 0, 2)):
        other = Complex(perceive(system.elements, x))
        assert (len(other.torsions_held), len(other.turning), len(other.ez)) == (held, turning, 0)
        numberings = Numberings(other, ComplexIdentity(other))
        y = numberings.canonical(x)
        copies = [numberings.copy(y, k) for k in range(len(numberings.orders))]
        assert len(copies) == 16 and {other.validated(z) for z in copies} == {""}


def test_double_bond_at_a_straight_donor_has_no_label():
    """The bend at the nitrogen atom of M-N=CHF is 10 degrees and can turn to the other side."""

    def bent(degrees):
        turn = np.radians(degrees)
        along, across = np.array([np.cos(turn), np.sin(turn), 0]), np.array([-np.sin(turn), np.cos(turn), 0])
        carbon = [1.9, 0, 0] + 1.26 * along
        x = [[0, 0, 0], [1.9, 0, 0], carbon, carbon + 0.55 * along + 0.95 * across, carbon + 0.68 * along - 1.17 * across]
        return np.array(x + [[-0.75, 2.12 * np.cos(t), 2.12 * np.sin(t)] for t in np.radians([10, 130, 250])])

    system = Complex(perceive(["Zn", "N", "C", "H", "F", "Cl", "Cl", "Cl"], bent(10), -2))
    assert system.mol.GetBondBetweenAtoms(1, 2).GetBondType() == Chem.BondType.DOUBLE
    assert not system.ez and not system.torsions_held
    assert {system.validated(bent(degrees)) for degrees in (10, 5, -5, -10)} == {""}


def bent_ketimide(degrees):
    """TiCl3(N=CHF), bent at the nitrogen atom, which also has a double bond to the metal."""
    turn = np.radians(degrees)
    along, across = np.array([np.cos(turn), np.sin(turn), 0]), np.array([-np.sin(turn), np.cos(turn), 0])
    x = [np.zeros(3), np.array([1.7, 0, 0])]
    x.append(x[1] + 1.28 * along)
    x += [x[2] + 0.55 * along + 0.95 * across, x[2] + 0.68 * along - 1.17 * across]
    x += [np.array([-0.7, 2.05 * np.cos(k), 2.05 * np.sin(k)]) for k in np.radians([10, 130, 250])]
    return ["Ti", "N", "C", "H", "F", "Cl", "Cl", "Cl"], np.array(x), (1, 2)


def bent_allene(degrees):
    """HgCl(CH=C=CHF), bent at the atom between the two double bonds."""
    first, on, up = np.radians(60), np.radians(60 + degrees), np.array([0, 0, 1])
    x = [np.zeros(3), np.array([2.07, 0, 0])]
    on = np.array([np.cos(on), np.sin(on), 0])
    x.append(x[1] + 1.31 * np.array([np.cos(first), np.sin(first), 0]))
    x.append(x[2] + 1.31 * on)
    x += [x[3] + 0.55 * on + 0.94 * up, x[3] + 0.68 * on - 1.16 * up]
    x += [x[1] + 1.09 * np.array([np.cos(first), -np.sin(first), 0]), np.array([-2.3, 0, 0])]
    return ["Hg", "C", "C", "C", "H", "F", "H", "Cl"], np.array(x), (1, 2)


def turned_phosphorane(degrees):
    """HgCl(PH2=NH) with the metal at the phosphorus atom."""
    arms = [np.array([0.5, 0.87 * np.cos(k), 0.87 * np.sin(k)]) for k in np.radians([0, 120, 240])]
    x, turn = [np.zeros(3), np.array([2.4, 0, 0])], np.radians(degrees)
    x.append(x[1] + 1.57 * arms[0])
    first = np.cross(arms[0], [0, 0, 1])
    first /= np.linalg.norm(first)
    side = np.cos(turn) * first + np.sin(turn) * np.cross(arms[0], first)
    x += [x[2] + 0.42 * arms[0] + 0.91 * side, *(x[1] + 1.4 * arm for arm in arms[1:]), np.array([-2.3, 0, 0])]
    return ["Hg", "P", "N", "H", "H", "H", "Cl"], np.array(x), (1, 2)


@pytest.mark.parametrize(
    "model, given, others",
    [
        (bent_ketimide, 25, (35, -25, -35)),
        (bent_allene, 25, (10, -10, -25)),
        (turned_phosphorane, 10, (100, 190, 280)),
    ],
)
def test_double_bonds_without_a_cis_and_a_trans_form(model, given, others):
    """The bend of the first two can turn to any side, and a P=N bond turns freely."""
    elements, x, (i, j) = model(given)
    system = Complex(perceive(elements, x))
    assert system.mol.GetBondBetweenAtoms(i, j).GetBondType() == Chem.BondType.DOUBLE
    assert not system.torsions_held and not system.ez
    assert [system.validated(model(degrees)[1]) for degrees in (given, *others)] == [""] * 4
    if model is bent_ketimide:  # often such a bend is real, so the search must not mix up its two sides
        assert np.abs(system.fingerprint(x) - system.fingerprint(model(-given)[1])).max() > 1


def test_double_bond_of_a_bent_atom_keeps_its_form():
    """An allene is not that bent. The search must not mix up what could be two isomers."""
    elements, x, _ = bent_allene(40)
    system = Complex(perceive(elements, x))
    assert len(system.torsions_held) == 1 and not system.validated(x)
    assert system.validated(bent_allene(-40)[1]) == "orientation"


def test_equal_ligands_of_which_one_is_straight():
    """Neither of the two has a cis and a trans form then, or they would not be equal any more."""

    def arm(place, degrees):
        turn, axis = np.radians(degrees), np.array(place) / np.linalg.norm(place)
        across = np.cross(axis, [0.1, 0.2, 1.0])
        across /= np.linalg.norm(across)
        along, up = np.cos(turn) * axis + np.sin(turn) * across, np.cos(turn) * across - np.sin(turn) * axis
        carbon = 1.95 * axis + 1.26 * along
        return [1.95 * axis, carbon, carbon + 0.55 * along + 0.95 * up, carbon + 0.68 * along - 1.17 * up]

    for bends in ((10, 25), (25, 10)):
        x = [np.zeros(3), *arm([1, 1, 1], bends[0]), *arm([1, -1, -1], bends[1])]
        x += [1.3 * np.array(place) for place in ([-1, 1, -1], [-1, -1, 1])]
        system = Complex(perceive(["Zn", *["N", "C", "H", "F"] * 2, "Cl", "Cl"], np.array(x), -2))
        assert system.kind[1] == system.kind[5] and not system.torsions_held and not system.ez
        numberings = Numberings(system, ComplexIdentity(system))
        y = numberings.canonical(np.array(x))
        copies = [numberings.copy(y, k) for k in range(len(numberings.orders))]
        assert len(copies) >= 4 and {system.validated(z) for z in copies} == {""}


def test_contacts_are_alike_if_only_the_lewis_structure_tells_their_atoms_apart():
    """Such as those of the oxygen atoms of a nitrate."""
    system, _ = setup("LAVSOR")
    (metal,) = system.metals
    pairs = {frozenset(pair): p for p, pair in enumerate(zip(system.i.tolist(), system.j.tolist()))}
    group = next(g for g in system.mol.GetSubstructMatches(Chem.MolFromSmarts("[O;X1]=,-[N,C;X3]=,-[O;X1]")))
    one, two = (pairs[frozenset((metal, oxygen))] for oxygen in (group[0], group[2]))
    assert system.rank[group[0]] != system.rank[group[2]]
    alike = system._alike_pairs(np.arange(len(system.i)) == one)
    assert alike[one] and alike[two]


def test_double_bond_to_phosphorus_can_turn_at_any_angle():
    """Here its angles are those of a flat double bond, or closer to them than to a right angle."""
    along, x = np.array([0.6, 0.8, 0]), [np.zeros(3), np.array([1.95, 0, 0])]
    first, second = np.array([0.8, -0.6, 0]), np.array([0, 0, 1.0])
    x.append(x[1] + 1.55 * along)
    x += [
        x[2] + 0.47 * along + 1.33 * (np.cos(turn) * first + np.sin(turn) * second)
        for turn in np.radians([0, 125, 235])
    ]
    x += [[-0.75, 2.12 * np.cos(turn), 2.12 * np.sin(turn)] for turn in np.radians([10, 130, 250])]
    system = Complex(perceive(["Zn", "N", "P", "H", "H", "H", "Cl", "Cl", "Cl"], np.array(x), -2))
    assert system.mol.GetBondBetweenAtoms(1, 2).GetBondType() == Chem.BondType.DOUBLE
    assert system.turning == {frozenset((1, 2))} and not system.torsions_held


def twisting():
    """KESTOU, its structure with the C=N bond of a donor twisted by any angle, and other elements.

    With the latter the carbon atom has two different groups.
    """
    system, _ = setup("KESTOU")
    ((_, donor, carbon, _),) = quartets = system.torsions_held
    given = np.degrees(system._dihedrals(system.reference, quartets)[0])
    atoms = side(system.mol, donor, carbon)
    axis = system.reference[carbon] - system.reference[donor]

    def twisted(degrees):
        turn = Rotation.from_rotvec(np.radians(180 + degrees - given) * axis / np.linalg.norm(axis))
        x = system.reference.copy()
        x[atoms] = turn.apply(x[atoms] - x[donor]) + x[donor]
        assert wrap(system._dihedrals(x, quartets)[0] - np.radians(180 + degrees)) == pytest.approx(0, abs=1e-6)
        return x

    group = next(n for n in system._near(carbon) if n != donor)
    hydrogen = next(a for a in side(system.mol, carbon, group) if system.elements[a] == "H")
    elements = [*system.elements]
    elements[hydrogen] = "F"
    return system, twisted, elements


def test_twisted_double_bond_can_turn_to_either_side():
    """The input is 34 degrees from flat. Only one of the two directions was valid."""
    system, twisted, elements = twisting()
    (angle,) = np.degrees(system.torsions_wanted)
    given = np.degrees(system._dihedrals(system.reference, system.torsions_held)[0])
    assert abs(angle) == 180 and 30 < 180 - abs(given) < 40
    # The two groups at the carbon atom are equal, so no angle makes another isomer.
    angles = -80, -50, -20, 0, 20, 50, 80
    assert "orientation" not in {system.validated(twisted(k)) for k in angles}
    assert not system.orientations(40.0)
    # The force field does not flatten the input.
    assert system.strain(system.reference) == pytest.approx(system.strain(system.reference * [1, 1, -1]))
    # With different groups, there is a limit, and a simulation has to hold the bond as well.
    for degrees, room, most in ((35, 40, 65), (52, 52, 82)):
        other = Complex(perceive(elements, twisted(degrees), 0))
        found = {k: other.validated(twisted(k)) for k in angles}
        assert found == {k: "orientation" if abs(k) > most else "" for k in angles}
        x = twisted(2 - degrees)
        assert ComplexIdentity(other).oriented(x) is x  # the force field does not turn it back
        ((_, middle, free),) = other.orientations(40.0)
        assert np.degrees(free) == pytest.approx(room, abs=1)
        assert abs(np.cos(middle)) == pytest.approx(1)


def test_alkoxides_turn_and_symmetric_groups_do_not_count():
    system, identity = setup("HUJMUU")
    ((metal, donors),) = system.metals.items()
    oxygen = [d for d in donors if system.elements[d] == "O"]
    turning = [frozenset(q[1:3]) for q in system.q]
    assert all(frozenset((metal, o)) in turning for o in oxygen)
    x, (butyl,) = system.reference, [n for n in system._near(oxygen[0]) if n != metal]
    assert butyl in system.caps and frozenset((oxygen[0], butyl)) not in turning
    assert identity.equivalent(x, turned(system, x, oxygen[0], butyl, 50))
    assert not identity.equivalent(x, turned(system, x, metal, oxygen[0], 90))
    # Exchanging the alkoxides reflects the sphere of this complex.
    numberings = Numberings(system, identity)
    swaps = [sign for order, sign in numberings.orders if order[oxygen[0]] == oxygen[1]]
    assert swaps and set(swaps) == {-1}
    y = numberings.copy(x, next(k for k, (o, s) in enumerate(numberings.orders) if s < 0))
    assert identity.equivalent(x, y) and system.check(y) == ""


@pytest.mark.parametrize("name", ["KABKOO", "HUJMUU"])
def test_shortcuts_for_symmetric_complexes_change_nothing(name):
    system, identity = setup(name)
    rng, x = np.random.default_rng(4), system.reference
    maps = identity._proper if len(identity._proper) >= 100 else np.repeat(identity._proper, 10, 0)
    results = []
    for size in (0.02, 0.1, 0.15, 0.2, 0.25, 0.4):
        a, b = identity._coords(x), identity._coords(x + rng.normal(0, size, x.shape))
        possible = identity._possible(a, b, maps)
        results.append(bool(identity._matches(a, b[maps]).any()))
        assert results[-1] == bool(len(possible) and identity._matches(a, b[possible]).any())
    assert results[0] and not results[-1]
    orders = Numberings(system, identity).distinct
    assert np.allclose(system.renumbered(x, orders), Organic.renumbered(system, x, orders))


# Optimizer -----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["XIYHIX", "KESTOU"])
def test_coordinates_at_a_metal(name):
    system, _ = setup(name)
    x, h = system.reference * 1.8897, 1e-4
    internal = system.internal(x)
    slopes = np.zeros((len(internal.constants), x.size))
    for k in range(x.size):
        step = h * np.eye(x.size)[k].reshape(x.shape)
        ends = internal.values(x + step), internal.values(x - step)
        slopes[:, k] = internal.difference(*ends) / (2 * h)
    assert np.allclose(internal.derivatives(x), slopes, atol=1e-6)
    # They describe every motion of the atoms, also of a ligand opposite to another one.
    size = np.linalg.svd(internal.derivatives(x), compute_uv=False)
    assert (size > 0.05).sum() == x.size - 6


def test_coordinates_follow_a_ligand_that_becomes_linear():
    system, _ = setup("KESTOU")
    x = system.reference * 1.8897
    metal = next(iter(system.metals))
    internal = Internal(system.mol, system.metals, x)
    bent = [d for d in system.metals[metal] if len(system._near(d)) == 2 and d not in internal.straight]
    donor = next(d for d in bent if system.elements[d] == "N")
    carbon = next(n for n in system._near(donor) if n != metal)
    axis = (x[donor] - x[metal]) / np.linalg.norm(x[donor] - x[metal])
    away = side(system.mol, donor, carbon)
    straight = x.copy()
    for i in away:
        straight[i] = x[donor] + axis * np.linalg.norm(x[i] - x[donor])
    assert internal.renewed(x) is None or donor in internal.renewed(x).straight
    new = internal.renewed(straight)
    assert donor in new.straight and new.renewed(straight) is None


def test_contacts_are_springs_in_the_starting_hessian():
    """The repulsion of UFF is much too stiff for atoms that are close to each other."""
    system, _ = setup("HUJMUU")
    x = system.rotate(system.reference, np.radians([60.0, 0, 0, 0, 0]))
    near, force = system.contacts(x)
    assert len(near) and (force <= 50).all() and (system.contact[near] > 0).all()
    nothing = lambda positions: np.zeros(x.size)
    monitor = type("Field", (), dict(CalcEnergy=nothing, CalcGrad=staticmethod(nothing)))()
    springs = Softened(system, monitor, x)
    springs.depth = np.zeros(len(near))  # only the springs, without what replaces the repulsion
    assert np.allclose(springs.CalcGrad(x.ravel()), 0)
    shift = 1e-4 * np.eye(x.size)
    rows = [(springs.CalcGrad(x.ravel() + d) - springs.CalcGrad(x.ravel() - d)) / 2e-4 for d in shift]
    assert np.allclose(rows, system.contact_hessian(x / BOHR) * backends.HARTREE / BOHR**2, atol=1e-3)
    # Together with UFF, nothing of its repulsion is left between these atoms.
    flat, slopes = x.ravel().tolist(), []
    for field in (system.curvature(x), system.field(system.at(x), held=False)):
        field.CalcEnergy(flat)
        slopes.append(np.reshape(field.CalcGrad(flat), (-1, 3)))
    i, j = system.i[near], system.j[near]
    u, r = x[i] - x[j], np.linalg.norm(x[i] - x[j], axis=1)
    usual, depth = (a[near] for a in system.repulsion)
    push = 12 * depth * ((usual / r) ** 12 - (usual / r) ** 6) / r
    expected = np.zeros_like(x)
    np.add.at(expected, i, (push / r)[:, None] * u)
    np.add.at(expected, j, -(push / r)[:, None] * u)
    assert np.allclose(slopes[0] - slopes[1], expected, atol=1e-6)


@pytest.mark.parametrize("name", ["JOMNUW", "HEKHUA", "KESTOU"])
def test_hessian_of_one_minimum_serves_all(name, monkeypatch):
    system, _ = setup(name)
    field = system.field(system.at(system.reference))

    def surface(x):
        flat = (x * BOHR).ravel().tolist()
        energy, slope = field.CalcEnergy(flat), np.array(field.CalcGrad(flat)).reshape(-1, 3)
        return energy / backends.HARTREE, slope * BOHR / backends.HARTREE

    monkeypatch.setattr(explore, "_worker", dict(system=system, surface=lambda: surface))
    x = system.relax(system.reference, 5000).x / BOHR
    hessian = np.concatenate([explore._slopes((x, atom)) for atom in range(len(x))])
    hessian = 0.5 * (hessian + hessian.T)
    internal = system.internal(x)
    known = Transfer(internal, x, hessian, system.contact_hessian)
    b = internal.derivatives(x)
    back = b.T @ known(internal, x) @ b
    values = np.linalg.eigvalsh(hessian)
    if values[6] > 1e-3:  # else it is changed on purpose
        assert np.abs(back - hessian).max() < 0.03 * np.abs(hessian).max()
    counts = []
    rng = np.random.default_rng(4)
    starts = [system.rotate(x * BOHR, rng.normal(0, 0.5, len(system.q))) / BOHR for _ in range(4)]
    for y in starts:
        internal = system.internal(y)
        assert set(internal.names()) and len(internal.names()) == len(internal.constants)
        for start in (None, known(internal, y)):
            calls = []
            minimize(internal, lambda z: calls.append(z) or surface(z), y, hessian=start, limit=200)
            counts.append(len(calls))
    assert sum(counts[1::2]) < 0.95 * sum(counts[::2])


def test_search_starts_with_the_hessian_of_its_input(monkeypatch):
    """It costs six evaluations for each atom and is only computed if the budget is much larger."""
    pytest.importorskip("tblite")
    monkeypatch.setattr(explore, "WORTH", 0.4)
    system, identity = setup("XIYHIX")
    info = dict(method="gfn2", solvent="gas", charge=-1, engine=engine("gfn2"), executable="")
    store, new, given = {}, [], []
    started = explore.started
    monkeypatch.setattr(explore, "started", lambda *start: given.append(start[4:]) or started(*start))

    def record(tag, meta, calculate):
        if tag not in store:
            new.append(tag)
            store[tag] = json.loads(json.dumps(calculate()))
        return store[tag]

    options = dict(seed=3, window=3.0, workers=3, timeout=60, attempts=10, record=record)
    full = explore.explore(system, identity, info, budget=300, **options)
    assert new[:2] == ["explore-input", "explore-hessian"]
    ((x, hessian),), size = given[-1], 3 * len(system.elements)  # all optimizations begin with it
    assert np.allclose(x * BOHR, store["explore-input"]["x"]) and hessian.shape == (size, size)
    assert full.evaluations >= 6 * len(system.elements) + store["explore-input"]["evaluations"]
    new.clear()
    again = explore.explore(system, identity, info, budget=300, **options)
    assert new == [] and again.history == full.history
    store.clear()
    explore.explore(system, identity, info, budget=250, **options)
    assert "explore-hessian" not in store


# Search --------------------------------------------------------------------------------------


def uff_energy(x):
    return dict(energy=explore._worker["system"].strain(np.asarray(x)), gradient=[], gain=-0.5)


def uff_relax(job, watch=None):
    result = explore._worker["system"].relax(np.asarray(job[0]), 200)
    good = result.x is not None and np.isfinite(result.energy) and result.reason in ("", "iterations")
    return dict(evaluations=12, **(dict(energy=result.energy, x=result.x.tolist()) if good else {}))


def uff_pull(job, watch=None):
    """The hydrogen atom comes to the metal, which costs 1 kcal/mol."""
    x, (metal, hydrogen), length = np.array(job[0]), *job[1:]
    row = dict(evaluations=30, energy=explore._worker["system"].strain(x) + 1.0)
    x[hydrogen] = x[metal] + (x[hydrogen] - x[metal]) * length / np.linalg.norm(x[hydrogen] - x[metal])
    return dict(row, x=x.tolist())


def stopped_when_known(job, watch=None):
    """The real watch, asked once at the end of an optimization with UFF."""
    row = uff_relax(job)
    if "x" in row and watch:
        x, energy = np.array(row["x"]) / BOHR, (row["energy"] + 0.05) / backends.HARTREE
        row.update(watch(energy, -1e-9, x) or {})
    return row


def sometimes_changed(job, watch=None):
    """In every third optimization, two different neighbouring donors change places."""
    row, system = uff_relax(job), explore._worker["system"]
    given = system.reference is system.given  # the optimization of the input, which comes first
    if "energy" in row and row["energy"] * 1e3 % 3 < 1 and not given:
        x, ((metal, donors),) = np.array(row["x"]), system.metals.items()
        a, *others = donors
        others = [d for d in others if system.elements[d] != system.elements[a]]
        b = min(others, key=lambda d: np.linalg.norm(x[d] - x[a]))
        x = swapped(system, x, metal, a, b)
        row.update(issue="coordination", energy=row["energy"] - 500, x=x.tolist())
    return row


def with_both_arms(job, watch=None):
    """The free arm of 1,2-diaminoethane has come close to platinum, in one of two equivalent numberings."""
    system, names = one_armed("NCCN")
    if explore._worker["system"].reference is explore._worker["system"].given:  # the input comes first
        return uff_relax(job)
    x = turned(system, turned(system, system.reference, 1, 2, 110), 0, 1, 340)
    x = x[names] if np.asarray(job[0]).sum() * 1e3 % 2 < 1 else x
    return dict(evaluations=12, energy=-1000.0, x=x.tolist())


def unconverged(*_, **__):
    return dict(evaluations=200)


@pytest.fixture
def surface(monkeypatch):
    monkeypatch.setattr(explore, "_energy", uff_energy)
    monkeypatch.setattr(explore, "_relax", uff_relax)
    monkeypatch.setattr(explore, "_pull", uff_pull)
    monkeypatch.setattr("PyConSolv.ensemble.backends._version", lambda *a: "xtb version 6.7.1", raising=False)
    return monkeypatch


def test_search_finds_other_conformers(surface):
    system, identity = setup("HEKHUA")
    found = [
        explore.explore(
            system, identity, dict(method="gfn2"), seed=5, window=6.0, budget=300, workers=w,
            timeout=60, attempts=10,
        )
        for w in (1, 3)
    ]  # fmt: skip
    rows, other = ([(r["energy"], np.asarray(r["x"]).tolist()) for r in f.minima.rows] for f in found)
    assert rows == other and len(rows) > 3
    assert all(system.validated(np.asarray(x)) == "" for _, x in rows)


@pytest.mark.parametrize("name", NAMES)
def test_bonds_that_a_metal_may_bind(name):
    system, _ = setup(name)
    x, path = system.reference.copy(), Chem.GetDistanceMatrix(system.mol)
    methyl = system.mol.GetSubstructMatches(Chem.MolFromSmarts("[CX4;H3]"))
    owner = {i: c for c, in methyl for i in system._near(c) if system.elements[i] == "H"}
    bonds = system.agostic(x)
    distance = {pair: np.linalg.norm(x[pair[0]] - x[pair[1]]) for pair, _ in bonds}
    for (metal, h), length in bonds:
        (carbon,) = system._near(h)
        assert metal in system.metals and system.elements[h] == "H" and system.elements[carbon] == "C"
        assert path[metal, h] > 2 and 1.6 < length < 2.4 and length + 0.2 < distance[metal, h] < 4.0
        others = [i for i in owner if h in owner and owner[i] == owner[h]]
        assert all(np.linalg.norm(x[i] - x[metal]) >= distance[metal, h] for i in others)
    for metal in system.metals:
        mine = [distance[pair] for pair, _ in bonds if pair[0] == metal]
        assert mine == sorted(mine) and len(mine) <= 6
    if bonds:  # a bound one needs no pull
        (metal, h), length = bonds[0]
        x[h] = x[metal] + (x[h] - x[metal]) * length / distance[metal, h]
        assert not {(metal, i) for i in owner if owner[i] == owner.get(h)} & {pair for pair, _ in system.agostic(x)}
        assert (metal, h) not in [pair for pair, _ in system.agostic(x)]


def test_conformers_of_equal_shape_are_all_listed(tmp_path, monkeypatch):
    """An agostic bond hardly moves the heavy atoms. The output once dropped the higher one of such a pair."""
    system, identity = setup("AQAHUY")
    minima = explore.Archive(identity)
    for energy in (0.0, 0.4, 0.8):
        minima.add(energy, system.reference, origin="pull", cost=1.0)
    state = SimpleNamespace(
        minima=minima, low=lambda: minima.low(3.0), changed={}, input_energy=None, input_problem=None,
        evaluations=3, relaxations=0, optimizations=3, operators={}, lost={}, queue={}, history=[],
        late=lambda: 0.0,
    )
    monkeypatch.setattr(explore, "explore", lambda *args, **settings: state)
    options = SimpleNamespace(seed=1, window=3.0, explore=9, workers=1, timeout=60)
    groups, stage = workflow._explore(tmp_path, system, identity, dict(method="gfn2", solvent="gas"), options)
    assert [g["energy"] for g in groups] == [0.0, 0.8] and stage["distinct"] == 2


def test_contacts_of_the_input_are_known_by_all_names():
    """A C-H bond to tungsten in the input. The search numbers equivalent atoms anew, so it can be another one."""
    for new_bonds in (True, False):
        system = Complex(load_complex(path("GIGKUG"), 1), new_bonds=new_bonds)
        numberings = Numberings(system, ComplexIdentity(system))
        x = numberings.canonical(system.reference)
        copies = [numberings.copy(x, k) for k in range(len(numberings.orders))]
        assert len(copies) == 24 and [system.validated(y) for y in copies] == [""] * 24
        assert not any(system.also_bound(y) for y in copies)
    # A second bond of the same kind is a new one.
    ((metal, h), _), = system._bound_bonds(system.reference)
    x, carbon = system.reference, system._near(h)[0]
    others = [a for a in range(len(system.rank)) if system.rank[a] == system.rank[carbon] and a != carbon]
    y, other = x.copy(), next(n for n in system._near(others[0]) if not system.heavy[n])
    y[other] = x[metal] + 1.9 * (x[other] - x[metal]) / np.linalg.norm(x[other] - x[metal])
    assert len(system.also_bound(y)) == 1 and system.overbound(y)


def test_agostic_bonds_are_named_and_can_be_excluded():
    """GFN2 makes such contacts of 1.8 to 2.0 angstrom that open in DFT."""
    system, identity = setup("AQAHUY")
    strict = Complex(load_complex(path("AQAHUY")), new_bonds=False)
    ((metal, h), length), *_ = system.agostic(system.reference)
    x = system.reference.copy()
    place = lambda distance: x[metal] + (x[h] - x[metal]) * distance / np.linalg.norm(x[h] - x[metal])
    for distance, bound in ((length, True), (length + 0.19, True), (length + 0.21, False)):
        y = x.copy()
        y[h] = place(distance)
        name = f"Zn{metal + 1}-H{h + 1} {distance:.2f}"
        assert system.also_bound(y) == ([name] if bound else [])
        assert strict.overbound(y) == bound and not system.overbound(y)
        assert not strict.overbound(y, explore.CLEAR)  # it could still open again
    y[h] = place(length)
    strict.accepted = [y]  # a contact that the input has, also with the other hydrogen atoms of a CH3
    assert not strict.overbound(y)
    kinds = [set(explore.Explorer(s, identity, 1, 3.0, None, None).operators) for s in (system, strict)]
    assert "pull" in kinds[0] and "pull" not in kinds[1]


def test_a_pull_ends_in_a_narrow_minimum(monkeypatch):
    system, _ = setup("AQAHUY")
    ((metal, hydrogen), _), *_ = system.agostic(system.reference)
    field = system.field(system.at(system.reference), held=False)
    depth, place = 0.0, 2.2  # kcal/mol and angstrom, for a well with a width of 0.1 angstrom

    def surface(y):
        flat = (y * BOHR).ravel().tolist()
        energy, slope = field.CalcEnergy(flat), np.array(field.CalcGrad(flat)).reshape(-1, 3)
        bond = (y[hydrogen] - y[metal]) * BOHR
        distance = np.linalg.norm(bond)
        well = depth * np.exp(-(((distance - place) / 0.1) ** 2) / 2)
        pull = well * (distance - place) / 0.1**2 * bond / distance
        slope[hydrogen] += pull
        slope[metal] -= pull
        return (energy - well) / backends.HARTREE, slope * BOHR / backends.HARTREE

    surface.evaluations = 0
    monkeypatch.setattr(explore, "_worker", dict(system=system, surface=lambda: surface))
    monkeypatch.setattr(system, "validated", lambda y: "")
    distance = lambda row: np.linalg.norm(np.subtract(row["x"][hydrogen], row["x"][metal]))
    usual = explore._minimum(system.reference.tolist())
    job = usual["x"], (metal, hydrogen), place
    back = explore._pull(job)
    assert distance(usual) > place + 0.5 and back["energy"] == pytest.approx(usual["energy"], abs=0.05)
    depth = 60.0
    same, bound = explore._minimum(usual["x"]), explore._pull(job)
    assert same["energy"] == pytest.approx(usual["energy"], abs=0.05)
    assert distance(bound) == pytest.approx(place, abs=0.1) and abs(bound["energy"] - usual["energy"]) > 1


def test_what_a_pull_finds_is_noticed(surface):
    system, identity = setup("AQAHUY")
    surface.setitem(explore._worker, "system", system)
    pool = SimpleNamespace(map=lambda function, jobs, **_: map(function, jobs))
    state = explore.Explorer(system, identity, 1, 6.0, pool, lambda tag, meta, calculate: calculate())
    state.keep(system.strain(system.reference), system.reference, "input")
    bonds = len(system.agostic(system.reference))
    assert bonds > 0 and state.pull(100) == {"pull"}
    assert state.evaluations == 30 * bonds and state.optimizations == bonds
    found, spent = state.promise["pull"]
    assert spent == 30 * bonds and found == state.operators["pull"]["found"] > 0
    state.minima.rows[1:] = []  # as if there were nothing else to pull at
    assert state.pull(100) == set() and state.evaluations == 30 * bonds


def test_search_pulls_bonds_to_the_metal(surface):
    """Each bond of each low minimum once, and what this finds and costs is booked."""
    system, identity = setup("AQAHUY")
    options = dict(seed=5, window=6.0, budget=900, timeout=60, attempts=10)
    options.update(operators=["explore", "pull"])
    runs = []
    for workers in (1, 3):
        tags, spent = [], []

        def record(tag, meta, calculate):
            tags.append(tag)
            result = calculate()
            spent.extend(row.get("evaluations", 1) for row in result.get("rows", [result]))
            return result

        state = explore.explore(system, identity, dict(method="gfn2"), workers=workers, record=record, **options)
        assert state.evaluations == sum(spent)
        runs.append((state, tags))
    state, tags = runs[0]
    assert [r["energy"] for r in state.minima.rows] == [r["energy"] for r in runs[1][0].minima.rows]
    assert sum(tag.endswith("pull") for tag in tags) > 0 and tags == runs[1][1]
    booked = state.operators["pull"]
    assert booked["proposals"] == len(state.pulled) > 0 and booked["cost"] == 30 * booked["proposals"]
    found = [i for i, r in enumerate(state.minima.rows) if r["origin"] == "pull"]
    assert len(found) >= booked["found"] > 0
    metal, hydrogen = np.transpose(system.reachable)
    goal = system.agostic(system.reference)[0][1]
    for i in found:
        x = state.minima.rows[i]["x"]
        assert np.linalg.norm(x[metal] - x[hydrogen], axis=1).min() == pytest.approx(goal, abs=0.01)


def test_large_complexes_get_more_steps_and_fewer_starts(surface):
    system, identity = setup("HEKHUA")
    options = dict(seed=5, window=2.0, budget=400, workers=2, timeout=60)
    attempts = lambda: explore.explore(system, identity, dict(method="gfn2"), **options).seeded["attempts"]
    assert system.settling == Organic.settling and attempts() == 100
    surface.setattr(Organic, "settling", 200)
    system = Complex(load_complex(path("HEKHUA")))
    assert len(system.elements) == 25 and system.settling == 625 and attempts() == 100 * 200 // 625


def test_similar_force_field_minima_get_another_chance():
    """They are set aside until starts may lie closer to each other."""
    system, identity = setup("HEKHUA")
    state = explore.Explorer(system, identity, 1, 3.0, None, None)
    priced = []
    state.price = lambda structures, kind, origin: priced.append((structures, kind))
    x, quartet = system.reference, system.q[0]
    first, near, far = (turned(system, x, *quartet[1:3], angle) for angle in (0, 22, 80))
    kept = state.sift([first, near, far], explore.FREE)
    assert [np.allclose(a, b) for a, b in zip(kept, (first, far), strict=True)] == [True, True]
    for y in kept:
        state.visited[explore.FREE].add(state.numberings.fingerprints(y))
    state.approach(1000)
    (((again,), kind),) = priced
    assert again is near and kind is explore.FREE and not state.aside
    assert state.reach == pytest.approx(explore.CLOSER)
    state.aside = [turned(system, x, *quartet[1:3], angle) for angle in (140, 180, 220)]
    state.approach(2)  # no more than the budget allows
    assert len(priced[1][0]) == 2
    state.aside, close = [], turned(system, x, *quartet[1:3], 8)
    assert len(state.sift([first, close], explore.HELD)) == 1 and not state.aside  # moves come back


def test_optimizations_that_find_nothing_new_end_early():
    """They end near a known minimum or far above the window, but not on the way to a new minimum."""
    system, identity = setup("HEKHUA")
    x = system.reference
    other = turned(system, x, *next(q for q in system.q if set(q[1:3]) & set(system.metals))[1:3], 90)
    assert not identity.equivalent(x, other)
    noise = np.random.default_rng(1).normal(0, 0.04, x.shape)
    watch = explore.Watch(identity, 10.0, [dict(energy=0.0, x=x), dict(energy=2.0, x=other)])
    kcal, bohr = 1 / backends.HARTREE, 1 / BOHR
    ask = lambda y, energy, change: watch(energy * kcal, change * kcal, y * bohr)
    assert ask(x + noise, 0.5, -0.1) == dict(stopped="known", energy=0.0, like=0)
    assert ask(other + noise, 2.5, -0.1)["like"] == 1
    assert ask(-x + noise, 0.5, -0.1)["like"] == 0  # its mirror image
    for y, energy, change in (
        (x + noise, -0.5, -0.1),  # below the known minimum
        (x + noise, 9.0, -0.01),  # too high above it to end there
        (x + 6 * noise, 0.5, -0.1),  # not close enough
        (other, 0.5, -0.1),  # below the minimum it resembles
        (other, 15.0, -0.1),  # may still fall by several kcal/mol
        (x + noise, -0.3, -0.05),  # has passed the known minimum
    ):
        assert ask(y, energy, change) is None
    assert ask(other, 15.0, -0.01)["stopped"] == "high"
    # A threefold group that has turned by 60 degrees can end in another minimum.
    ((atom, _),) = system.caps.items()
    metal = next(m for m, donors in system.metals.items() if atom in donors)
    for degrees, known in ((10, True), (60, False), (120, True)):
        y = turned(system, x, metal, atom, degrees)
        assert identity.equivalent(x, y) and bool(ask(y, 0.5, -0.1)) == known
    empty = explore.Watch(identity, np.inf, [])
    assert empty(0.0, 0.0, x * bohr) is None


def test_stopped_optimizations_change_no_result(surface):
    system, identity = setup("KESTOU")
    options = dict(window=2.0, budget=300, workers=3, timeout=60, attempts=20)
    for seed in range(3, 12):  # until a search has several low minima
        found = []
        for relax in (uff_relax, stopped_when_known):
            surface.setattr(explore, "_relax", relax)
            found.append(explore.explore(system, identity, dict(method="gfn2"), seed=seed, **options))
        full, stopped = found
        low = [[r["energy"] for r in s.minima.rows if r["energy"] < s.minima.floor + 6] for s in found]
        assert np.allclose(*low) and len(full.minima.rows) > 9
        assert full.high.rows == [] and "high" not in full.lost
        if len(low[0]) > 2 and stopped.high.rows:
            break
    else:
        raise AssertionError("No search has several low minima")
    assert stopped.lost["high"] >= len(stopped.high.rows) > 0
    assert len(stopped.minima.rows) + len(stopped.high.rows) == len(full.minima.rows)
    # A search that comes back to a known minimum counts the visit.
    watch = explore.Watch(identity, np.inf, stopped.minima.rows)
    x, energy = np.array(stopped.minima.rows[2]["x"]), stopped.minima.rows[2]["energy"]
    before = stopped.minima.rows[2]["seen"]
    row = dict(watch(energy / backends.HARTREE, 0.0, x / BOHR), x=x)
    assert row["like"] == 2 and stopped.ended(row, row["energy"], x) is False
    assert stopped.minima.rows[2]["seen"] == before + 1


def test_optimizations_end_when_a_donor_falls_into_the_metal(monkeypatch):
    system, identity = setup("AQAHUY")
    ((metal, donors),) = system.metals.items()
    x = system.reference

    class Hole:
        """Springs hold all atoms in their places but one donor, which the metal attracts."""

        evaluations = 0

        def __call__(self, y):
            self.evaluations += 1
            slope = 0.3 * (y - x / BOHR)
            slope[donors[-1]] = 0
            energy, bond = (slope**2).sum() / 0.6, y[donors[-1]] - y[metal]
            pull = 0.1 * bond / np.linalg.norm(bond)
            slope[donors[-1]] += pull
            slope[metal] -= pull
            return energy + 0.1 * np.linalg.norm(bond), slope

    hole = Hole()
    monkeypatch.setattr(explore, "_worker", dict(system=system, surface=lambda: hole))
    assert not system.collapsed(x)
    row = explore._minimum(x.tolist())
    assert row["stopped"] == "collapse" and row["issue"] == "bond"
    assert system.collapsed(np.array(row["x"])) and row["evaluations"] == hole.evaluations + 1 < 60
    state = explore.Explorer.__new__(explore.Explorer)
    state.evaluations = state.optimizations = 0
    state.identity, state.lost, state.changed = identity, dict(failed=0), {}
    state.begin(row)
    assert state.input_problem == "collapse" and state.changed == {} and state.lost["failed"] == 1


def test_bonds_that_the_input_does_not_have_are_named(monkeypatch):
    """GFN2 likes to bind a second oxygen atom of a triflate. The user has to see this."""
    system, _ = setup("HEKHUA")
    assert system.also_bound(system.reference) == []
    x = system.reference.copy()
    for i in (3, 5):  # a free oxygen atom and a nitrogen atom beside a donor
        x[i] = x[0] + 2.4 * (x[i] - x[0]) / np.linalg.norm(x[i] - x[0])
    assert system.also_bound(x.tolist()) == ["Pt1-O4 2.40"]
    monkeypatch.setattr(system, "accepted", [system.reference, x])
    assert system.also_bound(x) == []


def test_contacts_just_beyond_the_limit_are_not_new_if_they_become_a_little_shorter(monkeypatch):
    """The limit is sharp. The lowest conformer of some complexes was dropped for 0.01 angstrom."""
    system, _ = setup("HEKHUA")
    (limit,) = (w for (m, i), w in zip(system.loose, system.within) if i == 3)

    def at(length):
        x = system.reference.copy()
        x[3] = x[0] + length * (x[3] - x[0]) / np.linalg.norm(x[3] - x[0])
        return x

    assert system.also_bound(at(limit + 0.05)) == [] != system.also_bound(at(limit - 0.05))
    monkeypatch.setattr(system, "accepted", [at(limit + 0.05)])
    assert system.also_bound(at(limit - 0.05)) == system.also_bound(at(limit - 0.2)) == []
    assert len(system.also_bound(at(limit - 0.3))) == 1
    monkeypatch.setattr(system, "accepted", [at(limit + 0.35)])  # too far away to be a contact
    assert len(system.also_bound(at(limit - 0.05))) == 1
    monkeypatch.setattr(system, "accepted", [system.reference, at(limit - 0.05), at(limit + 0.05)])
    assert system.also_bound(at(limit - 0.6)) == []  # a contact of one of them


def test_atoms_next_to_a_donor_do_not_bind_to_its_metal(monkeypatch):
    """GFN2 can pull the carbon atom of a xanthate to palladium. In KAJXUR, this hid all real conformers."""
    _, (x, pulled), _ = read_xyz(path("xanthate-model"), every=True)
    system, _ = setup("xanthate-model")
    metal, first, second = 0, 3, 11

    def at(*lengths):
        y = x.copy()
        for atom, length in zip((first, second), lengths):
            y[atom] = x[metal] + length * (x[atom] - x[metal]) / np.linalg.norm(x[atom] - x[metal])
        return y

    assert system.validated(x) == "" and system.validated(pulled) == "new_bond"
    assert system.also_bound(pulled) == []  # these are no free donor atoms
    assert system.side_on(at(2.3)) and not system.side_on(at(2.45))
    # A contact of the input is not new, also if the other ligand makes it. A second one is.
    monkeypatch.setattr(system, "accepted", [at(2.3)])
    assert not system.side_on(at(2.3)) and not system.side_on(at(2.7, 2.2))
    assert system.side_on(at(2.3, 2.3)) and system.side_on(at(1.9))
    # One with a large angle at the donors is an ordinary contact. It does not hide a new one.
    ordinary = at(2.3)
    for donor in set(system._near(first)) & set(system.metals[metal]):
        ordinary[donor] = x[metal] + 1.4 * (x[donor] - x[metal]) / np.linalg.norm(x[donor] - x[metal])
    monkeypatch.setattr(system, "accepted", [ordinary])
    assert not system.side_on(ordinary) and system.side_on(at(2.7, 2.2))
    monkeypatch.setattr(system, "accepted", [x, pulled])
    assert system.validated(pulled) == ""


def test_atoms_next_to_a_donor_may_be_close_to_its_metal():
    """In a ligand that becomes chelating, and with an ordinary angle at the donor of a large metal."""

    def bent(x, metal, donor, atom, angle):
        """The atom turned about the donor until its angle there has this many degrees."""
        axis, arm, y = x[metal] - x[donor], x[atom] - x[donor], x.copy()
        axis /= np.linalg.norm(axis)
        side = arm - arm @ axis * axis
        side *= np.linalg.norm(arm) / np.linalg.norm(side)
        turn = np.radians(angle)
        y[atom] = x[donor] + np.cos(turn) * np.linalg.norm(arm) * axis + np.sin(turn) * side
        return y

    system, _ = setup("KIQDAT")
    metal, donor, middle, free = 0, 5, 14, 4  # one nitrogen atom of an N-C-N group is bound to zinc
    assert set(system._near(middle)) >= {donor, free} and free not in system.metals[metal]
    x = bent(system.reference, metal, donor, middle, 72)
    assert system.side_on(x)
    assert not system.also_bound(x)
    x[free] = x[metal] + 2.4 * (x[free] - x[metal]) / np.linalg.norm(x[free] - x[metal])
    assert not system.side_on(x) and system.also_bound(x)
    system, _ = setup("HUJMUU")
    close = [(m, d, n) for pairs in system.beside.values() for m, n in pairs for d in system._near(n)]
    metal, donor, carbon = next(c for c in close if c[1] in system.metals[c[0]] and system.elements[c[1]] == "O")
    limit = 1.1 * (system.radii[metal] + system.radii[carbon])
    for angle, bound in ((75, True), (88, False)):
        x = bent(system.reference, metal, donor, carbon, angle)
        assert np.linalg.norm(x[carbon] - x[metal]) < limit and system.side_on(x) == bound


def test_stretched_bonds_to_a_metal_are_named():
    """Of two equal ligands, either one can have the longer bond."""
    system, _ = setup("xanthate-model")
    x = system.reference
    assert system.stretched(x) == []
    metal, donors = next(iter(system.metals.items()))
    lengths = np.linalg.norm(x[donors] - x[metal], axis=1)
    for donor, length in zip(donors, lengths):
        for more, count in ((0.2, 0), (0.35, 1)):
            y = x.copy()
            y[donor] += more * (x[donor] - x[metal]) / length
            named = system.stretched(y)
            assert len(named) == count
            if named:
                assert named[0].startswith(f"Pd{metal + 1}-S{donor + 1} {length + more:.2f} instead of ")
    assert len(system.stretched(x[metal] + 1.2 * (x - x[metal]))) == 4


def test_new_bonds_to_a_metal_can_be_excluded(monkeypatch):
    """GFN2 binds free donor atoms that DFT leaves free. The search can drop such structures."""
    system, _ = setup("AQAHUY")
    strict = Complex(load_complex(path("AQAHUY")), new_bonds=False)
    assert system.arms and not strict.arms and strict.validated(strict.reference) == ""

    def moved(x, further):
        """The same structure with the free donor atom further away from the metal."""
        name, _ = system.also_bound(x)[0].split()
        metal, free = (int("".join(c for c in atom if c.isdigit())) - 1 for atom in name.split("-"))
        y = x.copy()
        y[free] += further * (x[free] - x[metal]) / np.linalg.norm(x[free] - x[metal])
        return y

    contacts, rng = explore.Contacts(system), np.random.default_rng(1)
    for x in (contacts.propose(rng) for _ in range(200)):
        x = None if x is None else system.tidy(x)
        if x is None or system.validated(x) or not system.also_bound(x):
            continue
        assert strict.validated(x) == "new_bond"
        away, close = moved(x, 0.4), moved(x, -0.5)
        if strict.validated(away) == system.validated(close) == "":
            break
    else:
        raise AssertionError("No proposal has an additional bond")
    assert strict.validated(close) == "new_bond"

    class Springs:
        """A surface whose only minimum has the distances of a given structure."""

        def __init__(self, end):
            self.first, self.second = np.triu_indices(len(end), 1)
            self.lengths, self.evaluations = self.distances(end / BOHR)[1], 0

        def distances(self, y):
            vectors = y[self.first] - y[self.second]
            return vectors, np.linalg.norm(vectors, axis=1)

        def __call__(self, y):
            self.evaluations += 1
            vectors, lengths = self.distances(y)
            change, slope = (lengths - self.lengths) / self.lengths, np.zeros_like(y)
            pull = (0.5 * change / self.lengths / lengths)[:, None] * vectors
            np.add.at(slope, self.first, pull)
            np.add.at(slope, self.second, -pull)
            return 0.25 * (change**2).sum(), slope

    def minimum(which, begin, end):
        monkeypatch.setattr(explore, "_worker", dict(system=which, surface=lambda: Springs(end)))
        return explore._minimum(begin.tolist())

    free_to_bind, dropped = (minimum(each, away, close) for each in (system, strict))
    assert "stopped" not in free_to_bind and "issue" not in free_to_bind
    assert dropped["stopped"] == "new_bond" and dropped["evaluations"] < free_to_bind["evaluations"]
    # A contact at the beginning can open again. Every fifth conformer of some complexes was lost here.
    assert strict.overbound(close, explore.CLEAR)
    opened = minimum(strict, close, away)
    assert "stopped" not in opened and "issue" not in opened and not strict.overbound(np.array(opened["x"]))


def test_other_compounds_are_reported(surface, tmp_path, capsys):
    """Minima with another coordination do not count, but the user hears of them."""
    describe = lambda m, o, e: dict(method=m, solvent=o.solvent, executable="")
    surface.setattr(backends, "describe", describe)

    surface.setattr(explore, "_relax", sometimes_changed)
    bonds, longer = iter([["Pt1-O4 2.40"]]), iter([["Pt1-N2 2.60 instead of 2.10"], ["Pt1-N2 2.40 instead of 2.10"]])
    surface.setattr(Complex, "also_bound", lambda self, x: next(bonds, []))
    surface.setattr(Complex, "stretched", lambda self, x: next(longer, []))
    command = ["--xyz", str(path("HEKHUA")), "--refine", "gfn2", "--explore", "300", "--workers", "2"]
    assert main([*command, "--output", str(tmp_path / "run")]) == 0
    stage = json.loads((tmp_path / "run" / "summary.json").read_text())["stages"][0]
    count = stage["changed"]["coordination"]["count"]
    assert 0 < count == stage["lost"]["failed"] and stage["distinct"] > 1
    assert "is bound to" in (text := capsys.readouterr().out)
    assert f"{count} of {stage['optimizations']} optimizations ended in another compound" in text
    assert "below the best conformer" in text
    assert ("The input relaxes" in text) == (stage["input_relative_kcal_mol"] > 3)
    elements, structures, comments = read_xyz(tmp_path / "run" / "changed.xyz", every=True)
    assert len(structures) == 1 and comments[0].endswith("kcal/mol coordination")
    # A conformer with an additional bond to the metal
    assert stage["also_bound"] == 1
    assert f"In 1 of {stage['distinct']} conformers, a free donor atom or a C-H bond has bound to a metal. search.xyz" in text
    assert stage["stretched"] == 2
    assert f"In 2 of {stage['distinct']} conformers, a bond to a metal is more than 0.25 angstrom longer" in text
    result = tmp_path / "run" / "search.xyz"
    first, second = read_xyz(result, every=True)[2][:2]
    assert first == "0.0000 kcal/mol search-000000, Pt1-O4 2.40, Pt1-N2 2.60 instead of 2.10"
    assert second.endswith(" kcal/mol search-000001, Pt1-N2 2.40 instead of 2.10")
    mols = list(Chem.SDMolSupplier(str(result.with_suffix(".sdf")), sanitize=False))
    assert [m.HasProp("also_bound") for m in mols] == [1] + [0] * (stage["distinct"] - 1)
    assert [m.HasProp("stretched") for m in mols] == [1, 1] + [0] * (stage["distinct"] - 2)
    rows, (*_, conformers) = json.loads(result.with_suffix(".json").read_text()), explicit._read(None, result, 0)
    assert [c["id"] for c in conformers] == [f"{i}-{row['id']}" for i, row in enumerate(rows, 1)]
    energies = [row["energy"] - rows[0]["energy"] for row in rows]
    assert np.allclose([c["energy"] for c in conformers], energies, atol=1e-4) and energies[-1] > 0


def test_an_unfavourable_input_is_reported(surface, tmp_path, capsys):
    """A DFT structure high above the lowest conformer can mean that the method ranks them wrongly."""
    describe = lambda m, o, e: dict(method=m, solvent=o.solvent, executable="")
    surface.setattr(backends, "describe", describe)
    first = explore._input_minimum
    raised = lambda *args: (row := first(*args)) | dict(energy=row["energy"] + 20)
    surface.setattr(explore, "_input_minimum", raised)
    command = ["--xyz", str(path("HEKHUA")), "--refine", "gfn2", "--explore", "300", "--workers", "2"]
    assert main([*command, "--output", str(tmp_path / "run")]) == 0
    stage = json.loads((tmp_path / "run" / "summary.json").read_text())["stages"][0]
    above = stage["input_relative_kcal_mol"]
    assert above >= 20
    text = f"The input relaxes to a structure {above:.1f} kcal/mol above the lowest conformer. Either"
    assert text in capsys.readouterr().out


def test_a_search_without_any_result_names_the_problem_of_the_input(surface, tmp_path, capsys):
    describe = lambda m, o, e: dict(method=m, solvent=o.solvent, executable="")
    surface.setattr(backends, "describe", describe)
    surface.setattr(explore, "_input_minimum", unconverged)
    surface.setattr(explore, "_relax", unconverged)
    command = ["--xyz", str(path("HEKHUA")), "--refine", "gfn2", "--explore", "300", "--workers", "1"]
    with pytest.raises(SystemExit) as end:
        main([*command, "--output", str(tmp_path / "run")])
    text = capsys.readouterr().err
    assert end.value.code == 1 and "The search found no valid minimum" in text
    assert "The input itself has none (not converged)" in text


@pytest.mark.parametrize(
    "energy, merged, broken, conformer, above, expected",
    [
        (-9, False, "", "orca-000002", 0, "The input (orca-000002) is lower than all conformers from the search"),
        (5, False, "", "orca-000002", 5, "The input (orca-000002) is 5.0 kcal/mol above the lowest conformer"),
        (1, True, "", "orca-000001", 1, "as another structure. It (orca-000001) is 1.0 kcal/mol above the lowest"),
        (-9, False, "0", "orca-000002", 0, "The input (orca-000002) is lower than all conformers from the search"),
        # A search of which nothing is left has ranked nothing wrongly.
        (9, False, "01", "orca-000002", 0, "Only the input (orca-000002) is left"),
        (9, False, "2", None, None, "orca-000002 (the input) ended in another compound (bond), 9.0 kcal/mol above"),
    ],
)
def test_the_input_is_a_candidate_for_dft(
    surface, tmp_path, capsys, energy, merged, broken, conformer, above, expected
):
    """Otherwise nobody would notice that DFT prefers it to all conformers of the search."""
    describe = lambda m, o, e: dict(method=m, solvent=o.solvent, executable="")
    surface.setattr(backends, "describe", describe)
    same, given, second = ComplexIdentity.equivalent, read_xyz(path("HEKHUA"))[1], []
    ((metal, (donor, *_)),) = setup("HEKHUA")[0].metals.items()

    def optimize(folder, info, elements, x, timeout):
        number, own = int(folder.parent.name[-1]), np.allclose(x, given, atol=1e-6)
        if number == 1:
            second.append(x)
        x = np.array(second[0] if own and merged else x)
        if str(number) in broken:
            x[donor] += x[donor] - x[metal]
        return dict(x=x.tolist(), energy=energy if own else number, lowest_cm=9)

    surface.setattr(backends, "optimize", optimize)
    surface.setattr(ComplexIdentity, "equivalent", lambda self, x, y: same(self, x, y) and np.allclose(x, y, atol=0.01))
    command = ["--xyz", str(path("HEKHUA")), "--refine", "gfn2", "--explore", "300", "--dft", "3"]
    assert main([*command, "--workers", "1", "--output", str(tmp_path / "run")]) == 0
    text, summary = capsys.readouterr().out, json.loads((tmp_path / "run" / "summary.json").read_text())
    stage = summary["stages"][1]
    parents = [json.loads((tmp_path / "run/records" / f"orca-{k:06}.json").read_text())["parent"] for k in range(3)]
    assert stage["attempts"] == 3 and parents[2] == "input" != parents[0]
    assert stage.get("input_conformer") == conformer and stage.get("input_relative_kcal_mol") == above
    assert expected in text and ("ranks this complex wrongly" in text) == (energy < 0)
    dropped = [f"orca-00000{k}" for k in broken]
    assert [f["id"] for f in stage["failures"]] == dropped
    assert (f"{len(broken)} of 3 structures dropped: {''.join(dropped[:1])}" in text) == bool(broken)
    lowest = min(e for k, e in enumerate((0, 1, energy)) if str(k) not in broken)
    for f, k in zip(stage["failures"], map(int, broken)):
        assert f["reason"] == "bond" and f["relative_kcal_mol"] == (0, 1, energy)[k] - lowest


def test_dft_keeps_a_conformer_whose_arms_have_changed_places(surface, tmp_path, capsys):
    """An optimization of the palladium complex YESFOR was lost because the other one of two arms was bound."""
    describe = lambda m, o, e: dict(method=m, solvent=o.solvent, executable="")
    surface.setattr(backends, "describe", describe)
    system, names = one_armed("NCCN")
    write_structures(tmp_path / "given.xyz", system.elements, [system.reference], [""])

    def optimize(folder, info, elements, x, timeout):
        own = np.allclose(x, system.reference, atol=1e-6)
        return dict(x=(np.array(x) if own else np.array(x)[names]).tolist(), energy=3.0 if own else 0.0, lowest_cm=9)

    surface.setattr(backends, "optimize", optimize)
    command = ["--xyz", str(tmp_path / "given.xyz"), "--charge", "-1", "--refine", "gfn2", "--explore", "300"]
    assert main([*command, "--dft", "2", "--workers", "1", "--output", str(tmp_path / "run")]) == 0
    text, stages = capsys.readouterr().out, json.loads((tmp_path / "run" / "summary.json").read_text())["stages"]
    assert stages[1]["accepted"] == stages[1]["attempts"] == 2 and not stages[1]["failures"]
    assert "dropped" not in text and "The input (orca-000001) is 3.0 kcal/mol above the lowest conformer" in text
    first, own = (json.loads((tmp_path / "run/records" / f"orca-{k:06}.json").read_text()) for k in range(2))
    assert first["renumbered"] and "renumbered" not in own
    assert all(system.validated(np.array(r["x"])) == "" for r in (first, own))


def test_dft_optimizes_a_conformer_only_once(surface, tmp_path):
    """The search lists a conformer twice if two equivalent arms are close to the metal."""
    describe = lambda m, o, e: dict(method=m, solvent=o.solvent, executable="")
    surface.setattr(backends, "describe", describe)
    surface.setattr(explore, "_relax", with_both_arms)
    done = lambda folder, info, elements, x, timeout: dict(x=np.asarray(x).tolist(), energy=0.0, lowest_cm=9)
    surface.setattr(backends, "optimize", done)
    system, _ = one_armed("NCCN")
    write_structures(tmp_path / "given.xyz", system.elements, [system.reference], [""])
    command = ["--xyz", str(tmp_path / "given.xyz"), "--charge", "-1", "--refine", "gfn2", "--explore", "300"]
    assert main([*command, "--dft", "3", "--workers", "1", "--output", str(tmp_path / "run")]) == 0
    search, dft = json.loads((tmp_path / "run" / "summary.json").read_text())["stages"]
    assert search["distinct"] == 2 and dft["attempts"] == dft["distinct"] == 2
    records = [json.loads((tmp_path / "run/records" / f"orca-{k:06}.json").read_text()) for k in range(2)]
    assert [r["parent"] for r in records] == ["search-000000", "input"]


def test_when_the_input_needs_no_place_of_its_own(tmp_path):
    system = Complex(load_complex(path("HEKHUA")))
    x, identity = system.reference, ComplexIdentity(system)
    rows = [dict(id=f"search-{k}", x=(x + k).tolist()) for k in range(3)]
    (tmp_path / "records").mkdir()

    def names(limit, **record):
        (tmp_path / "records" / "explore-input.json").write_text(json.dumps(record))
        return [r["id"] for r in workflow._with_input(tmp_path, system, identity, rows[:limit], limit)]

    assert names(2, x=x.tolist()) == ["search-0", "search-1"]  # already there
    assert names(1, evaluations=1) == ["search-0"]
    # The method of the search has no minimum or no energy for the input
    assert names(3, x=x.tolist(), issue="collapse") == names(3, evaluations=1) == ["search-0", "search-1", "input"]
    assert names(4, evaluations=1) == ["search-0", "search-1", "search-2", "input"]


def test_charge_and_options():
    info = backends.describe("gfn2", Options(xyz=str(path("XIYHIX")), charge=-1), ["Ni"])
    assert info["charge"] == -1
    assert "charge" not in backends.describe("gfn2", Options(smiles="CO"), ["C"])
    good = dict(xyz="a.xyz", explore=100, refine="gfn2")
    Options(**good, charge=1, new_bonds=False).validate()
    Options(**dict(good, refine="gxtb")).validate()
    for bad in (
        dict(xyz="a.xyz", refine="gfn2"),
        dict(good, refine="mace"),
        dict(smiles="CO", explore=100, refine="gfn2", charge=1),
        dict(smiles="CO", explore=100, refine="gfn2", new_bonds=False),
        dict(good, solvent="water", explicit=1.0),
        dict(good, solvent="water", explicit=1.0, topology="a.prmtop", charge=1),
        dict(good, solvent="water", explicit=1.0, topology="a.prmtop", frames=-1),
    ):
        with pytest.raises(ValueError):
            Options(**bad).validate()
    Options(**good, solvent="water", explicit=1.0, topology="a.prmtop").validate()


# Explicit solvent ----------------------------------------------------------------------------


def shuffled(tmp_path, seed=3):
    """Cisplatin with its atoms in another order than those of the topology."""
    elements, x = read_xyz(REFERENCE / "input.xyz")
    order = np.random.default_rng(seed).permutation(len(x))
    file = tmp_path / "shuffled.xyz"
    write_structures(file, [elements[i] for i in order], [x[order]], [""])
    return file


def test_topology_with_another_order(tmp_path):
    system = Complex(load_complex(shuffled(tmp_path)))
    order = atom_order(system, REFERENCE / "LIG_dry.prmtop")
    numbers, charge, terms = read(REFERENCE / "LIG_dry.prmtop")
    assert [system.mol.GetAtomWithIdx(int(i)).GetAtomicNum() for i in order] == numbers
    assert abs(charge) < 1e-3
    bonds = {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in system.mol.GetBonds()}
    assert {frozenset(order[pair].tolist()) for pair in terms["BOND"][0]} == bonds
    # Donors that are cis in the topology are cis in the complex.
    angles, _, wanted = terms["ANGLE"]
    metal = numbers.index(78)
    for (i, j, k), angle in zip(angles, wanted):
        if j == metal:
            u, v = (system.reference[order[a]] - system.reference[order[j]] for a in (i, k))
            now = np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
            assert abs(np.degrees(now - angle)) < 10


def test_calixarene_and_its_topology():
    """The largest example, with 252 atoms, and a topology that comes from the pipeline."""
    mol, topology = load_complex(path("calixarene")), path("calixarene").with_suffix(".prmtop")
    assert described(mol) == "Cu251 is bound to N105, N118, I252"
    system = Complex(mol)
    assert system.settling == 25 * 252
    order = atom_order(system, topology)
    assert sorted(order) == list(range(252)) and misfit(system, topology, order, system.reference) < 10
    rows = compared(system, topology, order, system.reference[None])
    assert len(rows) == 3 and all(abs(r["simulation"] - r["topology"]) < 0.1 for r in rows)
    (fit,) = fitting(system, ComplexIdentity(system), topology, [system.reference])
    assert np.array_equal(fit, system.reference)


def test_ligands_that_turn_without_torsion_terms(tmp_path):
    """MCPB.py sets the torsion terms at a metal to zero, so the user has to check the conformers."""
    system = Complex(load_complex(path("HEKHUA")))
    about = [q for q in system.q if set(q[1:3]) & set(system.metals)]
    every = np.arange(len(system.reference))
    names = lambda torsions: (
        write_topology(system, tmp_path / "own.prmtop", torsions=torsions),
        loose(system, tmp_path / "own.prmtop", every),
    )[1]
    found = names([])
    assert found and len(found) == len({frozenset(q[1:3]) for q in about})
    assert names([(*q, 0.0) for q in about]) == found
    first = [int(i) for i in about[0]]
    assert names([(*first[:3], -first[3], 1.0)]) == found  # an improper torsion
    rest = names([(*first, 1.0)])
    assert len(rest) == len(found) - 1 and set(rest) < set(found)
    # The copper atom of the calixarene only binds iodide and a rigid chelate
    mol, topology = load_complex(path("calixarene")), path("calixarene").with_suffix(".prmtop")
    system = Complex(mol)
    assert loose(system, topology, atom_order(system, topology)) == []


def test_topology_of_another_complex(tmp_path):
    system, _ = setup("cisplatin")
    n, cl = ([i for i in system.metals[0] if system.elements[i] == e] for e in ("N", "Cl"))
    file = tmp_path / "trans.xyz"
    write_structures(file, system.elements, [swapped(system, system.reference, 0, n[0], cl[0])], [""])
    with pytest.raises(ValueError, match="another arrangement"):
        atom_order(Complex(load_complex(file)), REFERENCE / "LIG_dry.prmtop")
    with pytest.raises(ValueError, match="without solvent"):
        atom_order(system, REFERENCE / "LIG_solv.prmtop")
    with pytest.raises(ValueError, match="not a complete AMBER topology"):
        atom_order(system, REFERENCE / "input.xyz")


@pytest.mark.parametrize("name", ["AQAHUY", "YESTOJ"])
def test_topology_that_lacks_a_bond_to_the_metal(name, tmp_path):
    """Nothing would hold this ligand in the simulation."""
    system, _ = setup(name)
    write_topology(system, tmp_path / "all.prmtop")
    assert sorted(atom_order(system, tmp_path / "all.prmtop")) == list(range(len(system.reference)))
    for metal, donors in system.metals.items():
        for donor in donors:
            write_topology(system, tmp_path / "less.prmtop", without=(metal, donor))
            with pytest.raises(ValueError, match="are not those of the complex"):
                atom_order(system, tmp_path / "less.prmtop")


def wilkinson():
    """RhCl(PPh3)3 with 663,552 equivalent numberings. The ligands overlap, which does not matter here."""
    ligand = Chem.AddHs(Chem.MolFromSmiles("P(c1ccccc1)(c1ccccc1)c1ccccc1"))
    AllChem.EmbedMolecule(ligand, randomSeed=1)
    y = ligand.GetConformer().GetPositions()
    y -= y[0]
    lone = -sum(y[n.GetIdx()] / np.linalg.norm(y[n.GetIdx()]) for n in ligand.GetAtomWithIdx(0).GetNeighbors())
    elements, x = ["Rh", "Cl"], [np.zeros((1, 3)), np.array([[2.4, 0, 0]])]
    for place in np.array([[0, 1.0, 0], [-1.0, 0, 0], [0, -1.0, 0]]):
        turn, _ = Rotation.align_vectors([-place], [lone / np.linalg.norm(lone)])
        elements += [a.GetSymbol() for a in ligand.GetAtoms()]
        x.append(turn.apply(y) + 2.3 * place)
    own = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in ligand.GetBonds()]
    first = [2 + k * ligand.GetNumAtoms() for k in range(3)]
    bonds = [(0, 1), *((0, f) for f in first), *((f + i, f + j) for f in first for i, j in own)]
    return Complex(perceive(elements, np.concatenate(x), 0, bonds))


def test_topology_with_many_equivalent_numberings(tmp_path):
    """All of them are too many to try, but only the places of the donors matter."""
    system = wilkinson()
    write_topology(system, tmp_path / "own.prmtop")
    rng = np.random.default_rng(1)
    for _ in range(4):
        order = rng.permutation(len(system.reference))
        other = Complex(Chem.RenumberAtoms(system.at(system.reference), order.tolist()))
        found = atom_order(other, tmp_path / "own.prmtop")
        # The rings of a phosphine can change places. Their angles at the phosphorus differ by up to 12 degrees.
        assert misfit(other, tmp_path / "own.prmtop", found, other.reference) < 15
        # The phosphine opposite of the chloride has its own place.
        chloride, _, opposite, _ = system.metals[0]
        assert order[found[[chloride, opposite]]].tolist() == [chloride, opposite]


def test_starting_structures_keep_the_orientation_of_the_ligands(tmp_path):
    """The mirror image of a conformer can fit the topology better, and yet be another isomer."""
    system, _ = setup("HUJMUU")
    ((quartet, angle, _),) = system.orientations()
    ((metal, donors),) = system.metals.items()
    first = turned(system, system.reference, *quartet[1:3], 45 - np.degrees(angle))
    oxygens = [d for d in donors if system.elements[d] == "O"]

    def bent(x, oxygen, degrees):
        carbon = next(n for n in system._near(oxygen) if n != metal)
        axis, y = np.cross(x[metal] - x[oxygen], x[carbon] - x[oxygen]), x.copy()
        turn = Rotation.from_rotvec(np.radians(degrees) * axis / np.linalg.norm(axis))
        behind = side(system.mol, metal, oxygen)
        y[behind] = turn.apply(x[behind] - x[oxygen]) + x[oxygen]
        return y

    system = Complex(perceive(system.elements, bent(first, oxygens[0], -20)))
    identity, x = ComplexIdentity(system), system.reference
    write_topology(system, tmp_path / "bent.prmtop")
    other = bent(first, oxygens[1], -20)
    order = atom_order(system, tmp_path / "bent.prmtop")
    mirrored = [other[o] * [1, 1, sign] for o, sign in identity.orders(donors) if sign < 0]
    worst = misfit(system, tmp_path / "bent.prmtop", order, [other, *mirrored])
    assert worst[1:].min() < worst[0] < 35
    fits = fitting(system, identity, tmp_path / "bent.prmtop", [x, other])
    assert not any(map(system.validated, fits))
    assert np.array_equal(fits[1], other)


def test_conformers_that_do_not_fit_the_topology():
    system, identity = setup("cisplatin")
    x, topology = system.reference, REFERENCE / "LIG_dry.prmtop"
    n, cl = ([i for i in system.metals[0] if system.elements[i] == e] for e in ("N", "Cl"))
    trans = swapped(system, x, 0, n[0], cl[0])
    turned = next(x[o] for o, sign in identity.orders(n) if sign > 0 and o[n[0]] == n[1])
    first, second, third, fourth = fitting(system, identity, topology, [trans, x, turned, trans])
    assert first is None and fourth is None
    # Equivalent donors get the places that they have in the first geometry that fits.
    angles, _, wanted = read(topology)[2]["ANGLE"]
    order = atom_order(system.adapted(second), topology)
    for y in (second, third):
        i, j, k = order[angles[order[angles[:, 1]] == 0]].T
        u, v = y[i] - y[j], y[k] - y[j]
        now = np.arccos((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1))
        assert np.degrees(np.abs(now - wanted[order[angles[:, 1]] == 0])).max() < 10
    assert fitting(system, identity, topology, [trans]) == [None]


def test_angles_at_the_donors_must_fit_the_topology(tmp_path):
    system, identity = setup("HUJMUU")
    ((metal, donors),) = system.metals.items()
    oxygen = next(d for d in donors if system.elements[d] == "O")
    behind = side(system.mol, metal, oxygen)
    carbon = next(a.GetIdx() for a in system.mol.GetAtomWithIdx(oxygen).GetNeighbors() if a.GetIdx() != metal)
    write_topology(system, tmp_path / "bent.prmtop")

    def bent(degrees):
        x = system.reference.copy()
        axis = np.cross(x[metal] - x[oxygen], x[carbon] - x[oxygen])
        turn = Rotation.from_rotvec(np.radians(degrees) * axis / np.linalg.norm(axis))
        x[behind] = turn.apply(x[behind] - x[oxygen]) + x[oxygen]
        return x

    fits = fitting(system, identity, tmp_path / "bent.prmtop", [bent(-45), system.reference, bent(-25)])
    assert [x is None for x in fits] == [True, False, False]
    order = atom_order(system, tmp_path / "bent.prmtop")
    assert misfit(system, tmp_path / "bent.prmtop", order, bent(-45)) == pytest.approx(45, abs=0.1)

    # Only this angle tells the two alkoxides apart. The numbering follows it.
    first = system.adapted(bent(-30))
    write_topology(first, tmp_path / "bent.prmtop")
    assert atom_order(first, tmp_path / "bent.prmtop")[oxygen] == oxygen
    mirrored = [first.reference[o] * [1, 1, sign] for o, sign in identity.orders(donors) if sign < 0]
    assert mirrored
    order = atom_order(system.adapted(mirrored[0]), tmp_path / "bent.prmtop")
    assert order[oxygen] != oxygen and system.elements[order[oxygen]] == "O"


def test_equivalent_atoms_get_the_same_charge(tmp_path):
    system, _ = setup("HUJMUU")
    ((metal, donors),) = system.metals.items()
    charges = np.random.default_rng(1).normal(0, 0.2, len(system.reference))
    charges -= charges.mean()
    write_topology(system, tmp_path / "raw.prmtop", charges)
    order = atom_order(system, tmp_path / "raw.prmtop")
    text, change = balanced(system, tmp_path / "raw.prmtop", order)
    (tmp_path / "even.prmtop").write_text(text)
    new = np.empty(len(charges))
    new[order] = [float(v) / 18.2223 for v in text.split("%FLAG CHARGE")[1].split("%FLAG")[0].split()[1:]]
    assert new.sum() == pytest.approx(0, abs=1e-6)
    assert change == pytest.approx(np.abs(new - charges).max(), abs=1e-6)
    # The alkoxides have different places at the metal, but the methyl groups in each are the same.
    assert new[[metal, *donors]] == pytest.approx(charges[[metal, *donors]], abs=1e-6)
    atoms = system.mol.GetAtoms()
    for oxygen in (d for d in donors if system.elements[d] == "O"):
        carbon = next(n for n in atoms[oxygen].GetNeighbors() if n.GetIdx() != metal)
        methyls = [n for n in carbon.GetNeighbors() if n.GetIdx() != oxygen]
        hydrogens = [h.GetIdx() for m in methyls for h in m.GetNeighbors() if h.GetAtomicNum() == 1]
        assert len(methyls) == 3 and len(hydrogens) == 9
        for same in ([m.GetIdx() for m in methyls], hydrogens):
            assert new[same] == pytest.approx(charges[same].mean(), abs=1e-6)
    kept = [t.split("%FLAG CHARGE")[0] + t.split("%FLAG BOND_FORCE")[1] for t in (text, (tmp_path / "raw.prmtop").read_text())]
    assert kept[0] == kept[1]
    assert len(read(tmp_path / "even.prmtop")[0]) == len(charges)


def write_topology(system, path, charges=None, without=(), torsions=()):
    """The parts of an AMBER topology that the program reads, for a complex in its input geometry.

    Each torsion has its four atoms and its force constant.
    """
    x, atoms = system.reference, system.mol.GetAtoms()
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in system.mol.GetBonds()]
    bonds = [pair for pair in bonds if {*pair} != {*without}]
    near = {i: [sum(pair) - i for pair in bonds if i in pair] for i in range(len(x))}
    angles = [(i, j, k) for j, ends in near.items() for i, k in combinations(ends, 2)]
    sections = dict(
        ATOMIC_NUMBER=[a.GetAtomicNum() for a in atoms],
        CHARGE=np.zeros(len(x)) if charges is None else charges * 18.2223,
        BOND_FORCE_CONSTANT=np.full(len(bonds), 300.0),
        BOND_EQUIL_VALUE=[np.linalg.norm(x[i] - x[j]) for i, j in bonds],
        ANGLE_FORCE_CONSTANT=np.full(len(angles), 50.0),
        ANGLE_EQUIL_VALUE=[AllChem.GetAngleRad(system.at(x).GetConformer(), *a) for a in angles],
        BONDS_INC_HYDROGEN=[],
        BONDS_WITHOUT_HYDROGEN=[n for t, (i, j) in enumerate(bonds, 1) for n in (3 * i, 3 * j, t)],
        ANGLES_INC_HYDROGEN=[],
        ANGLES_WITHOUT_HYDROGEN=[
            n for t, (i, j, k) in enumerate(angles, 1) for n in (3 * i, 3 * j, 3 * k, t)
        ],
        DIHEDRAL_FORCE_CONSTANT=[row[4] for row in torsions],
        DIHEDRALS_INC_HYDROGEN=[],
        DIHEDRALS_WITHOUT_HYDROGEN=[
            n for t, row in enumerate(torsions, 1) for n in (*(3 * i for i in row[:4]), t)
        ],
    )
    path.write_text("".join(f"%FLAG {k}\n%FORMAT(any)\n{' '.join(map(str, v))}\n" for k, v in sections.items()))


def five():
    """Zn(NH3)3Cl2, where ligands can change places."""
    third = np.radians(120)
    places = [[0, 0, 1], [0, 0, -1], *([np.cos(k * third), np.sin(k * third), 0] for k in range(3))]
    elements, x = ["Zn"], [np.zeros(3)]
    for place, donor in zip(np.array(places), ("Cl", "N", "Cl", "N", "N")):
        elements.append(donor)
        x.append(place * (2.3 if donor == "Cl" else 2.1))
        across = np.cross(place, [1, 2, 3]) / np.linalg.norm(np.cross(place, [1, 2, 3]))
        for k in range(3 if donor == "N" else 0):
            side = np.cos(k * third) * across + np.sin(k * third) * np.cross(place, across)
            elements.append("H")
            x.append(x[-1 - k] + 0.34 * place + 0.96 * side)
    return Complex(perceive(elements, np.array(x)))


def test_random_starts_have_the_arrangement_of_the_topology(tmp_path):
    """Around a metal with five donors, ligands can change places. The topology does not let them."""
    system = five()
    write_topology(system, tmp_path / "five.prmtop")
    (tmp_path / "run").mkdir()
    settings = dict(
        seed=1, groups=3, solvent="water", temperature=298.15, hottest=600.0, correct_lengths=True
    )
    prepare = partial(explicit._prepare, tmp_path / "run", system, [system.reference], settings)
    job = prepare(tmp_path / "five.prmtop")
    starts = np.load(tmp_path / "run" / "starts.npy")[:, np.argsort(job["order"])]
    order = atom_order(system, tmp_path / "five.prmtop")
    assert misfit(system, tmp_path / "five.prmtop", order, starts).max() < 35
    other = [y for y in map(system.embed, range(1, 40, 2)) if y is not None]
    assert misfit(system, tmp_path / "five.prmtop", order, other).max() > 50


def weighed(monkeypatch, root, system, others=lambda topology: []):
    """Text and result for frames close to the input, as if a simulation had written them."""
    topology, x, identity = root / "own.prmtop", system.reference, ComplexIdentity(system)
    write_topology(system, topology)
    frames = x + np.random.default_rng(2).normal(0, 0.03, (3, 50, 3, *x.shape))
    mixing = dict(round_trips=5, closest_copies=9.0, nanoseconds=1.0, acceptance=[])
    monkeypatch.setattr(explicit, "simulate", lambda *a, **k: None)
    monkeypatch.setattr(explicit, "load", lambda folder: (frames, mixing))
    (root / "explicit").mkdir()
    order = atom_order(system, topology).tolist()
    (root / "explicit" / "job.json").write_text(json.dumps(dict(order=order)))
    np.savez(root / "explicit" / "restart.npz", blocks=1)  # as from an earlier version
    args = root, system, identity, [*others(topology), dict(id="own", energy=2.0, x=x)]
    text = explicit.weigh(*args, solvent="water", nanoseconds=1.0, optimizer=None, topology=topology)["text"]
    return text, json.loads((root / "explicit.json").read_text())


def test_conformers_that_do_not_fit_get_no_population(monkeypatch, tmp_path):
    """They have the same torsions as others, and differ in the angles at the metal."""
    system = five()
    x, identity = system.reference, ComplexIdentity(system)

    def lowest(topology):
        starts = map(system.embed, range(1, 40, 2))
        trans = next(y for y in starts if fitting(system, identity, topology, [x, y])[1] is None)
        return [dict(id="lowest", energy=0.0, x=trans)]

    text, result = weighed(monkeypatch, tmp_path, system, lowest)
    assert result["misfits"] == ["lowest"] and "does not fit 1 of 2 conformers" in text
    assert [(s["conformers"], s["population"]) for s in result["states"]] == [(["own"], 1.0)]
    assert result["states"][0]["implicit_weight"] == 1 and result["covered"] == 1
    assert all(r["equilibrium"] == r["topology"] for r in result["metal_bonds"])
    assert (tmp_path / "explicit.xyz").read_text().splitlines()[1] == "100.00% own"
    assert result["without_torsion_terms"] == [] and "torsion terms" not in text


def test_user_should_check_ligands_that_turn(monkeypatch, tmp_path):
    text, result = weighed(monkeypatch, tmp_path, Complex(load_complex(path("HEKHUA"))))
    assert result["without_torsion_terms"] == ["Pt1-N7"]
    assert "Ligands can turn about Pt1-N7, but the topology has no torsion terms there. Compare" in text


def test_frames_in_mirror_images_count(monkeypatch):
    """They look like another isomer than the input. Other names for equivalent atoms solve it."""
    first, _ = setup("HUJMUU")
    ((quartet, angle, _),) = first.orientations()
    x = first.tidy(turned(first, first.reference, *quartet[1:3], 40 - np.degrees(angle)))
    system = Complex(perceive(first.elements, x))
    identity, ((_, angle, _),) = ComplexIdentity(system), system.orientations()
    order, sign = next((o, s) for o, s in identity.orders(identity._bound) if s < 0)
    mirrored = x[order] * [1, 1, sign]
    assert np.degrees(angle) > 31 and system.validated(mirrored) == "orientation"
    assert np.allclose(identity.oriented(mirrored), x) and identity.oriented(x) is x
    assert np.abs(np.degrees(system._dihedrals(system.tidy(mirrored), [quartet]) + angle)) > 5  # pulled away

    def end(job):
        """Stands in for an optimization, which can also end in the mirror image."""
        y = np.asarray(job[0])
        y = y[order] * [1, 1, sign] if turns else y
        issue = explore._worker["system"].validated(y)
        return dict(energy=1.0, x=y.tolist(), evaluations=1, **(dict(issue=issue) if issue else {}))

    monkeypatch.setattr(explore, "_energy", lambda x: dict(energy=0.0, gradient=[], gain=0.0))
    monkeypatch.setattr(explore, "_relax", end)
    frames = np.broadcast_to(x, (2, 100, 3, *x.shape)).copy()
    frames[:, ::2] = mirrored
    method, known = dict(info=dict(method="gfn2"), workers=2, timeout=60), [dict(id="a", energy=1.0, x=x)]
    for turns in (False, True):
        result = quench.quench(system, identity, frames, known, method)
        assert result["failed"] == 0 and result["covered"] == 1 and len(result["conformers"]) == 1
        assert identity.equivalent(np.array(result["conformers"][0]["x"]), x)
    monkeypatch.setattr(identity.__class__, "relabelled", lambda self, x: None)
    assert quench._accepted(dict(energy=1.0, x=mirrored, issue="orientation", evaluations=3), identity) == dict(evaluations=3)


def test_strained_bonds_to_the_metal_are_named(monkeypatch, tmp_path):
    """Forces between the ligands can pull a donor closer than the topology wants."""
    system = Complex(load_complex(shuffled(tmp_path)))
    x, topology = system.reference, REFERENCE / "LIG_dry.prmtop"
    ((metal, donors),) = system.metals.items()
    chlorine = next(d for d in donors if system.elements[d] == "Cl")
    noise = np.random.default_rng(2).normal(0, 0.03, (3, 50, 3, *x.shape))
    frames, away = x + noise, x[chlorine] - x[metal]
    frames[:, 10:, :, chlorine] -= 0.15 * away / np.linalg.norm(away)
    (tmp_path / "explicit").mkdir()
    order = atom_order(system, topology)
    (tmp_path / "explicit" / "job.json").write_text(json.dumps(dict(order=order.tolist())))
    _, wanted = metal_bonds(system, topology, order)
    np.savez(tmp_path / "explicit" / "restart.npz", lengths=(wanted + 0.2) / 10)
    mixing = dict(round_trips=5, closest_copies=9.0, nanoseconds=1.0, acceptance=[])
    monkeypatch.setattr(explicit, "simulate", lambda *a, **k: None)
    args = tmp_path, system, ComplexIdentity(system), [dict(id="a", energy=0.0, x=x)]
    for data, count in ((frames, 1), (x + noise, 0)):
        monkeypatch.setattr(explicit, "load", lambda folder: (data, mixing))
        run = partial(explicit.weigh, solvent="water", nanoseconds=1.0, optimizer=None, topology=topology)
        text = run(*args)["text"]
        rows = json.loads((tmp_path / "explicit.json").read_text())["metal_bonds"]
        assert len(rows) == 4 and text.count("instead of") == count
        assert all(r["equilibrium"] - r["topology"] == pytest.approx(0.2, abs=2e-3) for r in rows)
        off = {r["bond"]: r["simulation"] - r["topology"] for r in rows}
        assert off.pop(f"Pt{metal + 1}-Cl{chlorine + 1}") == pytest.approx(-0.15 * count, abs=0.04)
        assert max(map(abs, off.values())) < 0.05


def test_simulation_uses_the_order_of_the_topology(tmp_path):
    system = Complex(load_complex(shuffled(tmp_path)))
    folder = tmp_path / "run"
    folder.mkdir()
    settings = dict(
        seed=1, groups=1, solvent="water", temperature=298.15, hottest=600.0, correct_lengths=True
    )
    job = explicit._prepare(folder, system, [system.reference], settings, REFERENCE / "LIG_dry.prmtop")
    numbers, _, terms = read(folder / job["solute"])
    (metal,) = np.flatnonzero(np.array(numbers) == 78)
    lengths = {tuple(b): r for b, r in zip(terms["BOND"][0].tolist(), terms["BOND"][2]) if metal in b}
    assert {(i, j): 10 * r for i, j, r in job["lengths"]} == pytest.approx(lengths) and len(lengths) == 4
    starts = np.load(folder / "starts.npy")
    assert starts.shape == (explicit.LEVELS, 11, 3)
    assert np.allclose(starts[0], system.reference[job["order"]])
    for i, j in terms["BOND"][0]:
        assert np.linalg.norm(starts[:, i] - starts[:, j], axis=1).max() < 2.6
    # Frames come back in the order of the search.
    frames = np.repeat(starts[None, : explicit.UNSCALED], 4, axis=0) / 10
    slot, tally = np.zeros((4, 9), int), np.ones((2, 9))
    np.savez(folder / "block-0000.npz", x=frames, slot=slot, tally=tally, gap=np.ones(4))
    (folder / "job.json").write_text(json.dumps(dict(job, blocks=1)))
    x, _ = explicit.load(folder)
    assert np.allclose(x[0, 0, 0], system.reference, atol=1e-5)
    with pytest.raises(ValueError, match="needs an AMBER topology"):
        explicit.simulate(folder, system, [system.reference])
    (other := tmp_path / "as-it-is").mkdir()
    settings["correct_lengths"] = False
    job = explicit._prepare(other, system, [system.reference], settings, REFERENCE / "LIG_dry.prmtop")
    assert job["lengths"] == []


def test_states_of_a_complex():
    system, identity = setup("HUJMUU")
    states = explicit.States(system, identity)
    assert not any(q[1] in system.caps or q[2] in system.caps for q in states.quartets)
    x = system.reference
    ((metal, donors),) = system.metals.items()
    oxygen = next(d for d in donors if system.elements[d] == "O")
    frames = np.array([turned(system, x, metal, oxygen, a) for a in [0, 5, -5, 120, 125, 115] * 20])
    wells, _ = states.fit(frames).assign(frames)
    _, label = np.unique(wells, axis=0, return_inverse=True)
    label = label.ravel()[:6].tolist()
    assert len(set(label[:3])) == len(set(label[3:])) == 1 and label[0] != label[3]


def test_a_ligand_that_turns_over_is_an_error():
    """A few structures beyond the limit do not matter, because the simulation pulls them back."""
    system, identity = setup("HUJMUU")
    ((quartet, angle, _),) = system.orientations()
    frames = np.broadcast_to(system.reference, (1, 200, 3, *system.reference.shape)).copy()
    known = [dict(id="a", energy=0.0, x=system.reference)]
    # The limit is 90 degrees from the middle of the allowed range, not from the conformer.
    inside = turned(system, system.reference, *quartet[1:3], -85 - np.degrees(angle))
    seen = np.degrees(explicit.dihedrals(inside[None], [quartet]))[0, 0]
    assert abs(seen) < 90 < abs(seen - np.degrees(angle))
    frames[0, 100:, 0] = inside
    explicit.analyse(system, identity, frames, known)
    over = turned(system, system.reference, *quartet[1:3], 180)
    frames[0, 100:104, 1] = over
    explicit.analyse(system, identity, frames, known)
    frames[0, 100:120, 1] = over
    with pytest.raises(RuntimeError, match="turns a ligand over"):
        explicit.analyse(system, identity, frames, known)


def test_conformers_of_a_complex_from_a_file(tmp_path):
    system, _ = setup("HUJMUU")
    ((metal, donors),) = system.metals.items()
    oxygen = next(d for d in donors if system.elements[d] == "O")
    file = tmp_path / "both.xyz"
    other = turned(system, system.reference, metal, oxygen, 15)
    write_structures(file, system.elements, [system.reference, other], ["1.2500 kcal/mol a", "by hand"])
    again, identity, conformers = explicit._read(None, file, 0)
    assert isinstance(again, Complex)
    assert [(c["id"], c["energy"]) for c in conformers] == [("1-a", 1.25), ("2", 0.0)]
    rule = quench.heavy_rule(identity, again.heavy)
    assert rule.equivalent(conformers[0]["x"], conformers[0]["x"])
    (quartet, *_), = system.orientations()
    other = turned(system, system.reference, *quartet[1:3], 180)
    write_structures(file, system.elements, [system.reference, other], ["", ""])
    with pytest.raises(ValueError, match="2 is no conformer of structure 1: orientation"):
        explicit._read(None, file, 0)


def test_file_with_a_double_bond_that_can_turn(tmp_path):
    """It is twisted by 70 degrees in one structure, which all others would take for another isomer."""
    _, twisted, elements = twisting()
    file = tmp_path / "all.xyz"
    for degrees in ((70, 10, 0), (0, 70, 10), (10, 5, 0, 70)):
        write_structures(file, elements, [twisted(k) for k in degrees], [""] * len(degrees))
        system, _, conformers = explicit._read(None, file, 0)
        assert len(conformers) == len(degrees) and not system.torsions_held and len(system.turning) == 1
    write_structures(file, elements, [twisted(k) for k in (0, 10, 170)], [""] * 3)
    with pytest.raises(ValueError, match="Structure 3 is no conformer of structure 2: double_bond_stereo"):
        explicit._read(None, file, 0)


def test_file_of_a_search_without_new_bonds(tmp_path):
    """Then only those contacts of free donor atoms count that one of the structures has."""
    system, _ = setup("AQAHUY")
    contacts, rng = explore.Contacts(system), np.random.default_rng(1)
    made = (system.tidy(x) for x in (contacts.propose(rng) for _ in range(100)) if x is not None)
    bound = next(x for x in made if x is not None and not system.validated(x) and system.also_bound(x))
    one, two = tmp_path / "one.xyz", tmp_path / "two.xyz"
    write_structures(one, system.elements, [system.reference], [""])
    write_structures(two, system.elements, [system.reference, bound], ["", ""])
    for file, new_bonds, issue in ((one, True, ""), (one, False, "new_bond"), (two, False, "")):
        assert explicit._read(None, file, 0, new_bonds)[0].validated(bound) == issue
    with pytest.raises(ValueError, match="only for metal complexes"):
        explicit.populations(tmp_path / "run", "conformers.sdf", new_bonds=False)


def test_alkylidene_swings_as_far_as_in_the_conformers(tmp_path, monkeypatch):
    """The conformers at both ends of its range are the same isomer, whichever comes first."""
    system, _ = setup("HUJMUU")
    ((quartet, angle, _),) = system.orientations()
    swings = [-50, 25, -10]
    structures = [turned(system, system.reference, *quartet[1:3], a) for a in swings]
    assert Complex(perceive(system.elements, structures[0], 0)).validated(structures[1]) == "orientation"
    write_structures(tmp_path / "all.xyz", system.elements, structures, [""] * 3)
    again, _, conformers = explicit._read(None, tmp_path / "all.xyz", 0)
    assert len(conformers) == 3 and np.allclose(again.given, structures[2], atol=1e-4)
    ((atoms, centre, room, fold),) = explicit._held(again, [c["x"] for c in conformers])
    # Mirror images swing to the other side.
    seen = np.degrees(explicit.dihedrals(np.array(structures), [atoms])[:, 0])
    assert abs(np.degrees(centre)) < 0.1 and fold == 1
    assert np.degrees(room) == pytest.approx(np.abs(seen).max(), abs=0.1)
    ((_, centre, room, _),) = explicit._held(system, [system.reference])
    assert abs(centre) < 1e-6 and room == pytest.approx(abs(angle))
    # The two forms of a complex with a stereocentre are different compounds.
    monkeypatch.setattr(ComplexIdentity, "orders", lambda self, atoms: [(np.arange(len(system.elements)), 1)])
    ((_, centre, room, _),) = explicit._held(system, [system.reference])
    assert centre == pytest.approx(angle) and room == 0
    changed = turned(system, system.reference, *quartet[1:3], 180)[None]
    assert explicit._turned_over(system, changed, [system.reference]) == 1


def test_settings_that_cannot_work_are_refused_at_once(tmp_path):
    topology = REFERENCE / "LIG_dry.prmtop"
    run = partial(explicit.populations, tmp_path / "out", solvent="water")
    with pytest.raises(ValueError, match="neutral"):
        run(xyz=REFERENCE / "input.xyz", topology=topology, charge=2)
    with pytest.raises(ValueError, match="needs an AMBER topology"):
        run(xyz=REFERENCE / "input.xyz")
    (tmp_path / "in.sdf").write_text(Chem.MolToMolBlock(Chem.MolFromSmiles("CO")) + "$$$$\n")
    with pytest.raises(ValueError, match="only for metal complexes"):
        run(tmp_path / "in.sdf", topology=topology)
    assert not (tmp_path / "out").exists()


def test_file_with_a_long_bond_to_the_metal(tmp_path):
    system, _ = setup("AQAHUY")
    ((metal, donors),) = system.metals.items()
    donor, x = donors[-1], system.reference.copy()
    x[donor] = x[metal] + (x[donor] - x[metal]) * 2.55 / np.linalg.norm(x[donor] - x[metal])
    assert len(connect(system.elements, x)) < system.mol.GetNumBonds()
    write_structures(tmp_path / "long.xyz", system.elements, [system.reference, x], ["", ""])
    again, _, conformers = explicit._read(None, tmp_path / "long.xyz", 0)
    assert again.metals == system.metals and len(conformers) == 2


def test_file_in_which_a_free_donor_binds_at_times(tmp_path):
    """A contact in one of the structures is no bond of the complex, whichever comes first."""
    system, _ = setup("AQAHUY")
    ((metal, donors),) = system.metals.items()
    contacts, bound = explore.Contacts(system), None
    for seed in range(40):
        x = contacts.propose(np.random.default_rng(seed))
        x = None if x is None else system.tidy(x)
        if x is not None and not system.validated(x) and len(connect(system.elements, x)) > system.mol.GetNumBonds():
            bound = x
            break
    assert bound is not None
    for k, order in enumerate(([bound, system.reference], [system.reference, bound])):
        file = tmp_path / f"{k}.xyz"
        write_structures(file, system.elements, order, ["", ""])
        again, _, conformers = explicit._read(None, file, 0)
        assert again.metals == system.metals and len(conformers) == 2
