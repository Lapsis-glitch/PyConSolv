"""Conformer populations in explicit solvent.

Implicit solvent models rank conformers well enough to find them, but not to weigh them where the
solvent binds to the solute. This stage simulates many copies of the molecule in one solvent box
with solute tempering (see explicit_worker.py) and counts how often each conformer occurs.

A state is a combination of torsional wells of the heavy atoms. The wells come from the simulation
itself. Combinations related by molecular symmetry or reflection count as one. Wells with less than
0.5% of a torsion are not resolved. States measure convergence. To compare the populations with the
conformers of a search, frames are optimized with its method (see quench.py).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from PyConSolv.ensemble import backends
from PyConSolv.ensemble.backends import digest
from PyConSolv.ensemble.complexes import (
    Complex,
    ComplexIdentity,
    lasting,
    perceive,
    read_xyz,
    write_structures,
)
from PyConSolv.ensemble.identity import Identity
from PyConSolv.ensemble.search import Organic
from PyConSolv.ensemble.surface import engine
from PyConSolv.ensemble.workflow import Options, _atomic, _lock
from PyConSolv.sampling.molecule import wrap
from .gaff import _bonds, parametrize
from .quench import MOST, averages, minima, quench
from .topology import (
    WRONG,
    atom_order,
    balanced,
    compared,
    fitting,
    loose,
    metal_bonds,
    misfit,
    renumberings,
)

# SMILES for GAFF2 and density in g/mL at 298 K. Water is TIP3P.
SOLVENTS = {
    "water": (None, 0.997),
    "methanol": ("CO", 0.786),
    "acetonitrile": ("CC#N", 0.776),
    "dmso": ("CS(C)=O", 1.095),
    "dmf": ("CN(C)C=O", 0.944),
    "acetone": ("CC(C)=O", 0.784),
    "thf": ("C1CCOC1", 0.882),
    "dichloromethane": ("ClCCl", 1.316),
    "chloroform": ("ClC(Cl)Cl", 1.479),
    "toluene": ("Cc1ccccc1", 0.862),
    "hexane": ("CCCCCC", 0.655),
}
LEVELS, UNSCALED = 9, 3  # copies per group and how many of them are not tempered
GAP = 1.0  # nm between the closest approach of neighbouring copies, more than the cutoff
STRIDE, FRAMES = 250, 1000  # steps of 4 fs between frames, frames per file
LEAST = 0.005  # share of a torsion that a well needs
RARE = 0.001  # less populated states are not listed as conformers
PORTION = 2**21  # numberings times structures that are compared at once
ROOM = 40.0  # degrees by which the axis of a crowded biaryl can turn freely
STRAINED = 0.1  # angstrom by which the mean length of a bond to a metal may differ from the topology
WORKER = Path(__file__).with_name("explicit_worker.py")
CODE = ("explicit", "explicit_worker", "gaff", "topology")  # what a simulation depends on


# Conformational states -----------------------------------------------------------------------


def coordinates(system):
    """Atom quartets whose dihedral angles define a conformer of the heavy atoms."""
    mol = system.mol
    quartets = [q for q in system.q if mol.GetAtomWithIdx(int(q[3])).GetAtomicNum() > 1]
    quartets += system.flips
    for moving, p, q, r in system.invertible:
        if system.heavy[[moving, p, q, r]].all():
            quartets.append((p, moving, q, r))
    # Exchanging two equivalent branches inverts the atom between them. Without its handedness,
    # different conformers would coincide, such as axial and equatorial cyclohexanol.
    for a in mol.GetAtoms():
        near = [b.GetIdx() for b in a.GetNeighbors() if b.GetAtomicNum() > 1]
        tetrahedral = a.GetHybridization() == Chem.HybridizationType.SP3 and a.GetAtomicNum() != 7
        tetrahedral &= a.GetIdx() not in system.caps
        if tetrahedral and len(near) >= 3 and a.GetIdx() not in system.stereo:
            quartets.append((near[0], a.GetIdx(), near[1], near[2]))
    rings = mol.GetRingInfo()
    for atoms, bonds in zip(rings.AtomRings(), rings.BondRings()):
        if not system._pucker(atoms, bonds):
            continue
        n = len(atoms)
        for i in range(n):
            quartet = tuple(atoms[(i + k) % n] for k in range(4))
            if system._turns(mol.GetBondBetweenAtoms(*quartet[1:3]).GetIdx()):
                quartets.append(quartet)
    return [tuple(map(int, q)) for q in quartets]


def dihedrals(x, quartets):
    """Angles in radians for coordinates of shape (..., atoms, 3)."""
    if not quartets:
        return np.zeros((*np.shape(x)[:-2], 0))
    i, j, k, l = np.array(quartets).T
    a = x[..., j, :] - x[..., i, :]
    b = x[..., k, :] - x[..., j, :]
    c = x[..., l, :] - x[..., k, :]
    u, v = np.cross(a, b), np.cross(b, c)
    sine = (np.cross(u, v) * b).sum(-1) / np.linalg.norm(b, axis=-1)
    return np.arctan2(sine, (u * v).sum(-1))


def histogram(angles):
    """How many angles there are in each degree of a full turn, from -180 degrees on."""
    place = np.floor((wrap(np.ravel(angles)) + np.pi) * 180 / np.pi).astype(int) % 360
    return np.bincount(place, minlength=360)


def basins(count, width=np.radians(12), prominence=0.7, share=LEAST):
    """Boundaries between the populated wells of one torsion, at the minima of its histogram.

    Neighbouring maxima belong to one well if the density between them stays above `prominence`
    times the lower maximum. Wells with less than `share` of the samples join a neighbour.
    """
    bins = 180
    count = count.reshape(bins, 2).sum(axis=1)
    grid = 2 * np.pi * np.arange(bins) / bins
    kernel = np.exp((np.cos(grid) - 1) / width**2)
    density = np.fft.irfft(np.fft.rfft(count) * np.fft.rfft(kernel / kernel.sum()), bins)
    density = np.maximum(density, 0)
    peaks = np.flatnonzero((density >= np.roll(density, 1)) & (density > np.roll(density, -1)))
    peaks = [int(i) for i in peaks if density[i] > 1e-6 * density.max()]

    def valley(a, b):
        """Position of the lowest density between two peaks and its value.

        The middle of an empty stretch, so that a symmetric distribution has symmetric boundaries.
        """
        path = np.arange(a, b if b > a else b + bins)
        value = density[path % bins]
        level = value.min() + 1e-3 * min(density[a], density[b])
        first = last = int(value.argmin())
        while first > 0 and value[first - 1] <= level:
            first -= 1
        while last < len(path) - 1 and value[last + 1] <= level:
            last += 1
        return path[0] + (first + last + 1) / 2, value.min()

    while len(peaks) > 1:
        pairs = list(zip(peaks, peaks[1:] + peaks[:1]))
        cuts, floors = zip(*[valley(a, b) for a, b in pairs])
        depth = [f / min(density[a], density[b]) for f, (a, b) in zip(floors, pairs)]
        inside = []
        for low, high in zip(cuts[-1:] + cuts[:-1], cuts):
            low, high = round(low) % bins, round(high) % bins
            inside.append(count[np.arange(low, high if high > low else high + bins) % bins].sum())
        k, small = int(np.argmax(depth)), int(np.argmin(inside))
        if depth[k] > prominence:
            pair = (k, (k + 1) % len(peaks))
            peaks.pop(min(pair, key=lambda i: density[peaks[i]]))
        elif inside[small] < share * count.sum():
            peaks.pop(small)
        else:
            return np.sort(wrap(-np.pi + 2 * np.pi * np.array(cuts) / bins))
    return np.zeros(0)


def portions(count, numberings=1):
    """Slices of a list of structures that are small enough to compare all numberings at once."""
    size = max(1, min(4096, PORTION // numberings))
    return [slice(k, k + size) for k in range(0, count, size)]


class States:
    """Assign heavy-atom conformers, with symmetry-related ones merged."""

    def __init__(self, system, identity):
        self.quartets = coordinates(system)
        used = sorted({a for q in self.quartets for a in q})
        orders = [(np.asarray(order), sign) for order, sign in identity.orders(used)]
        images = [[tuple(order[list(q)].tolist()) for q in self.quartets] for order, _ in orders]
        # Symmetric ligands have thousands of equivalent numberings, but few different torsions.
        self.torsions = sorted({q for image in images for q in image})
        place = {q: k for k, q in enumerate(self.torsions)}
        shape = len(orders), len(self.quartets)
        self.image = np.array([[place[q] for q in image] for image in images], int).reshape(shape)
        self.sign = np.array([sign for _, sign in orders])  # -1 for reflections
        # Half a turn of these rings gives an equivalent numbering that is not among those above.
        rings = {identity._keep[k] for pairs in identity.exchanges for k in pairs.ravel()}
        self.fold = np.array([1 + bool({q[0], q[-1]} & rings) for q in self.quartets], int)
        self.cuts = None

    def fit(self, x):
        """Locate the wells from a sample of structures."""
        angles = np.concatenate([dihedrals(x[part], self.torsions) for part in portions(len(x))])
        seen, self.cuts, self.count = {}, [], []
        for image, fold in zip(self.image.T, self.fold.tolist()):
            total = np.zeros(360, dtype=int)
            pairs, times = np.unique(np.c_[image, self.sign], axis=0, return_counts=True)
            for (k, sign), number in zip(pairs.tolist(), times.tolist()):
                if (k, sign, fold) not in seen:
                    seen[k, sign, fold] = histogram(sign * fold * angles[:, k])
                total += number * seen[k, sign, fold]
            self.cuts.append(basins(total))
            self.count.append(total.reshape(72, 5).sum(axis=1))
        return self

    def visited(self, angles):
        """Were all torsions of these structures populated in the sample, within about 20 degrees?

        Structures in other places have no well of their own and would be given a neighbouring one.
        """
        good = np.ones(len(angles), dtype=bool)
        for q, count in enumerate(self.count):
            near = sum(np.roll(count, k) for k in range(-3, 4))
            turned = wrap(self.fold[q] * angles[:, q])
            place = np.floor((turned + np.pi) * 36 / np.pi).astype(int) % 72
            good &= near[place] >= LEAST * count.sum()
        return good

    def assign(self, x):
        """Canonical well indices of each structure, and the torsions that lead to them."""
        parts = [self._canonical(x[part]) for part in portions(len(x), len(self.sign))]
        wells, angles = zip(*parts)
        return np.concatenate(wells), np.concatenate(angles)

    def _canonical(self, x):
        """The same for a few structures.

        Of all equivalent numberings, the one with the lowest indices counts. They are compared
        torsion by torsion.
        """
        angles, structures = dihedrals(x, self.torsions), np.arange(len(x))
        mirrored = (self.sign < 0).astype(int)
        lowest, places = np.ones((len(self.sign), len(x)), dtype=bool), []
        for image, fold, cuts in zip(self.image.T, self.fold.tolist(), self.cuts):
            turned = [np.searchsorted(cuts, wrap(sign * fold * angles)) for sign in (1, -1)]
            places.append((np.array(turned) % max(1, len(cuts))).astype(np.int16))
            if len(cuts):
                mine = places[-1][mirrored, :, image]
                mine[~lowest] = len(cuts)
                lowest &= mine == mine.min(axis=0)
        best = lowest.argmax(axis=0)
        wells = [place[mirrored[best], structures, image[best]] for place, image in zip(places, self.image.T)]
        shape = len(x), len(self.quartets)
        return (
            np.array(wells, dtype=int).T.reshape(shape),
            self.sign[best][:, None] * angles[structures[:, None], self.image[best]],
        )

    def mean(self, angles):
        """Mean torsions of structures in one state, and which structure is closest to them."""
        mean = np.angle(np.exp(1j * self.fold * angles).mean(axis=0)) / self.fold
        return mean, int(np.cos(self.fold * (angles - mean)).sum(axis=1).argmax())


# Simulation ----------------------------------------------------------------------------------


def _extent(mol, geometries):
    """Central heavy atom and the largest distance of any atom from it, in nm."""
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    x = np.array(geometries)
    far = np.linalg.norm(x[:, heavy, None] - x[:, None], axis=-1).max(axis=2).max(axis=0)
    return heavy[int(far.argmin())], float(far.min()) / 10


def interpreter(python=None):
    """Python that can import OpenMM."""
    python = str(python or sys.executable)
    test = subprocess.run([python, "-c", "import openmm"], capture_output=True, text=True)
    if test.returncode:
        raise ValueError(
            f"{python} cannot import OpenMM. Install it there or name another interpreter."
        )
    return python


def simulate(
    folder,
    system,
    starts,
    *,
    solvent="water",
    nanoseconds=10.0,
    groups=3,
    temperature=298.15,
    hottest=900.0,
    seed=701,
    platform="auto",
    python=None,
    topology=None,
    correct_lengths=True,
):
    """Run or continue a simulation in folder. starts are geometries in angstrom, best ones first.

    The first group of copies starts from the best ones, the others from random embedded structures,
    so that agreement between the groups shows convergence. topology is an AMBER topology of the
    solute alone, which takes the place of GAFF2. Metal complexes need one. There, starts should hold
    all conformers, because they show how far a ligand with a double bond to the metal can turn. Other
    equilibrium values then give the bonds to the metal the lengths in the topology as mean lengths,
    unless correct_lengths is False.
    """
    if topology is None and isinstance(system, Complex):
        raise ValueError("A metal complex needs an AMBER topology, for example LIG_dry.prmtop")
    if solvent not in SOLVENTS:
        raise ValueError(f"Unknown solvent {solvent}. Choose from {', '.join(SOLVENTS)}")
    if not 0 < nanoseconds <= 10000 or type(groups) is not int or not 1 <= groups <= 8:
        raise ValueError("Choose a positive simulation time and one to eight groups")
    if not 0 < temperature < hottest <= 3000:
        raise ValueError("Temperatures must be positive and hottest above temperature")
    if not 0 <= seed < 2**31 - 10**7:  # the worker adds a number for each block
        raise ValueError("Choose a seed between 0 and 2137483647")
    folder, mol = Path(folder), system.mol
    python = interpreter(python)
    # The result must not depend on the starting structures. They may change when a run is resumed.
    settings = dict(
        smiles=Chem.MolToSmiles(Chem.RemoveHs(mol)),
        solvent=solvent,
        groups=groups,
        temperature=temperature,
        hottest=hottest,
        seed=seed,
        code=[digest(Path(__file__).with_name(f"{name}.py")) for name in CODE],
    )
    if topology:
        settings.update(topology=digest(topology), correct_lengths=correct_lengths)
    # The length is not part of the settings, so that a finished run can be extended.
    blocks = int(np.ceil(nanoseconds * 1e6 / 4 / STRIDE / FRAMES))
    finished = (folder / f"block-{blocks - 1:04}.npz").exists()
    done = folder / "settings.json"
    if done.exists():
        old, new = json.loads(done.read_text()), json.loads(json.dumps(settings))
        if topology and "correct_lengths" not in old:  # an earlier version, which never corrected them
            old["correct_lengths"] = new["correct_lengths"] = False
        code = old.pop("code"), new.pop("code")
        if old != new:
            raise ValueError("Changed settings. Use a new directory.")
        if code[0] != code[1] and not finished:
            raise ValueError("Another version of PyConSolv has begun this simulation. Use a new directory.")
    else:
        if folder.exists():
            shutil.rmtree(folder)  # an earlier preparation was interrupted
        folder.mkdir(parents=True)
        job = _prepare(folder, system, starts[:LEVELS], settings, topology, _held(system, starts))
        _atomic(folder / "job.json", job)
        _atomic(done, settings)
    job = json.loads((folder / "job.json").read_text())
    job.update(blocks=blocks, platform=platform)
    _atomic(folder / "job.json", job)
    if not finished:
        command = [python, str(WORKER), str(folder)]
        env = dict(os.environ, PYCONSOLV_CALLER=str(os.getpid()))
        with (folder / "worker.log").open("a") as log:
            code = subprocess.run(command, stdout=log, stderr=log, env=env)
        if code.returncode:
            last = (folder / "worker.log").read_text().strip().splitlines()[-1:]
            raise RuntimeError(f"The simulation failed: {' '.join(last)}")
    return job


def _equivalents(system, atoms, conformers):
    """The conformers with their mirror images and other numberings, unless these are other isomers.

    Structures that differ only for other than the given atoms are listed once.
    """
    allowed = renumberings(system, ComplexIdentity(system), atoms, conformers)
    alike = [np.asarray(x)[order] * [1.0, 1.0, sign] for order, sign in allowed for x in conformers]
    return np.array([*conformers, *alike])


def _held(system, conformers):
    """Torsions that the simulation holds: their atoms, angle, free width (radians) and symmetry.

    A topology has no torsion terms at the metal, so nothing else keeps a ligand with a double bond to
    it in its syn or anti form. Such a ligand may turn as far as it does in the conformers and in their
    equivalents.
    """
    held = []
    for quartet, angle, room in system.orientations(ROOM):
        fold = int(system.fold[system.torsions_held.index(quartet)])
        if set(quartet[1:3]) & set(system.metals):
            alike = _equivalents(system, quartet, conformers)
            turned = wrap((dihedrals(alike, [quartet])[:, 0] - angle) * fold) / fold
            angle += (turned.max() + turned.min()) / 2
            room = (turned.max() - turned.min()) / 2
        held.append((quartet, float(wrap(angle)), float(room), fold))
    return held


def _prepare(folder, system, starts, settings, topology=None, held=()):
    """Parametrize the solute and the solvent and lay out the box."""
    mol, copies, moved = system.mol, settings["groups"] * LEVELS, 0.0
    order = np.arange(mol.GetNumAtoms())  # atom of the molecule behind each atom of the topology
    lengths = []
    if topology:
        order = atom_order(system, topology)
        if settings["correct_lengths"]:
            pairs, wanted = metal_bonds(system, topology, order)
            lengths = [[*pair, length / 10] for pair, length in zip(pairs.tolist(), wanted.tolist())]
    rng = np.random.default_rng([settings["seed"], 4])
    random, wanted = [], max(copies, 40)
    for _ in range(50 * wanted):
        seed = int(rng.integers(1, 2**31 - 1))
        # The angles of the topology would trap donors that start in another arrangement. With an even
        # seed they have that of the lowest conformer, see Complex.embed.
        x = system.embed(seed - seed % 2 if topology else seed, tries=20)
        x = None if x is None else system.tidy(x)
        if x is None or system.validated(x):
            continue
        if not topology or misfit(system, topology, order, x) <= WRONG:
            random.append(x)
        if len(random) == wanted:
            break
    else:
        raise RuntimeError("Could not embed enough random structures of the molecule")
    starts = [np.asarray(x) for x in starts]
    first = [starts[i % len(starts)] for i in range(LEVELS)]
    chosen = first + random[: copies - LEVELS]
    if topology:
        (folder / "solute").mkdir()
        text, moved = balanced(system, topology, order)
        (folder / "solute" / "solute.prmtop").write_text(text)
    else:
        # Extended structures have the charges least disturbed by internal hydrogen bonds.
        spread = np.argsort([-np.linalg.norm(x - x.mean(0)) for x in random])
        parametrize(mol, [random[i] for i in spread[:3]] + first[:2], folder / "solute")
    place = np.argsort(order)
    smiles, density = SOLVENTS[settings["solvent"]]
    if smiles:
        small = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(small, randomSeed=1)
        AllChem.MMFFOptimizeMolecule(small)
        geometry = small.GetConformer().GetPositions()
        parametrize(small, [geometry], folder / "solvent", residue="SOL")
    anchor, reach = _extent(mol, random + starts)
    ratio = settings["temperature"] / settings["hottest"]
    hot = LEVELS - UNSCALED
    np.save(folder / "starts.npy", np.array(chosen)[:, order])
    return dict(
        order=order.tolist(),
        charge_change=moved,
        solute="solute/solute.prmtop",
        solvent="solvent/solute.prmtop" if smiles else "",
        density=density,
        spacing=max(2.4, 2 * 1.05 * reach + GAP),
        lattice=_lattice(copies),
        ladder=[1.0] * UNSCALED + [ratio ** (i / hot) for i in range(1, hot + 1)],
        anchor=int(place[anchor]),
        rigid=[
            place[[b.GetBeginAtomIdx(), b.GetEndAtomIdx()]].tolist()
            for b in mol.GetBonds()
            if b.GetBondType() == Chem.BondType.DOUBLE
        ],
        held=[[*place[list(quartet)].tolist(), *rest] for quartet, *rest in held],
        lengths=lengths,
        temperature=settings["temperature"],
        stride=STRIDE,
        frames=FRAMES,
        seed=settings["seed"],
    )


def _lattice(copies):
    """The most compact box of whole cells with one copy each."""
    shapes = [
        (a, b, copies // (a * b))
        for a in range(1, copies + 1)
        for b in range(1, copies + 1)
        if copies % (a * b) == 0
    ]
    return list(min(shapes, key=lambda s: (max(s) - min(s), s)))


# Analysis ------------------------------------------------------------------------------------


def load(folder):
    """Unscaled copies as (groups, frames, copies, atoms, 3) in angstrom, and how they mixed."""
    folder = Path(folder)
    job = json.loads((folder / "job.json").read_text())
    data = [np.load(folder / f"block-{i:04}.npz") for i in range(job["blocks"])]
    x = np.concatenate([d["x"] for d in data]).astype(float) * 10
    if "order" in job:
        x = x[..., np.argsort(job["order"]), :]
    frames, _, atoms, _ = x.shape
    x = x.reshape(frames, -1, UNSCALED, atoms, 3).transpose(1, 0, 2, 3, 4)
    tried, accepted = sum(d["tally"] for d in data)
    mixing = dict(
        round_trips=round_trips(np.concatenate([d["slot"] for d in data])),
        acceptance=(accepted / np.maximum(1, tried)).round(3).tolist()[: LEVELS - 1],
        closest_copies=round(10 * float(min(d["gap"].min() for d in data)), 1),
        nanoseconds=frames * STRIDE * 4e-6,
    )
    return x, mixing


def round_trips(slot, levels=LEVELS, unscaled=UNSCALED):
    """Number of returns from the hottest level to an unscaled one, over all copies."""
    trips = 0
    for path in slot.T:
        ends = path[(path == levels - 1) | (path < unscaled)] == levels - 1
        trips += int((ends[:-1] & ~ends[1:]).sum())
    return trips


def _changed_stereo(system, x, reference):
    """Share of structures with another configuration than the reference."""
    changed = np.zeros(len(x), dtype=bool)
    if system.ez:
        cis = np.array([1 if cis else -1 for _, cis in system.ez])
        changed |= (np.cos(dihedrals(x, [q for q, _ in system.ez])) * cis < 0).any(axis=1)
    for i in system.stereo:
        near = [a.GetIdx() for a in system.mol.GetAtomWithIdx(i).GetNeighbors()][:3]
        hand = [np.linalg.det(y[..., near, :] - y[..., [i], :]) for y in (x, reference)]
        changed |= hand[0] * hand[1] < 0
    return float(changed.mean())


def _turned_over(system, x, conformers):
    """Share of structures in which a held ligand is closer to its other orientation.

    The simulation always pulls it back, so a few of them do not matter.
    """
    turned = np.zeros(len(x), dtype=bool)
    for quartet, angle, _, fold in _held(system, conformers):
        if fold == 1:
            turned |= np.abs(wrap(dihedrals(x, [quartet])[:, 0] - angle)) > np.pi / 2
    return float(turned.mean())


def by_torsion(states, wells, angles, groups):
    """Shares of the populated wells of each torsion, on average and in every group of copies.

    In a molecule with many side chains, every combination of wells is rare. The groups then have few of
    them in common even if each torsion on its own is converged.
    """
    rows = []
    for quartet, cuts, fold, place, angle in zip(
        states.quartets, states.cuts, states.fold.tolist(), wells.T, angles.T
    ):
        number = max(1, len(cuts))
        count = np.array([np.bincount(own, minlength=number) for own in place.reshape(groups, -1)])
        share = count / count.sum(axis=1, keepdims=True)
        seen = np.flatnonzero(count.sum(axis=0))
        middle = [np.angle(np.exp(1j * fold * angle[place == k]).mean()) / fold for k in seen]
        rows.append(
            dict(
                atoms=list(quartet),
                degrees=np.degrees(middle).round(1).tolist(),
                shares=share.mean(axis=0)[seen].round(4).tolist(),
                groups=share[:, seen].round(4).tolist(),
            )
        )
    return rows


def analyse(system, identity, x, conformers=(), *, discard=0.2, blocks=5, temperature=298.15):
    """Populations of all states seen in x, with errors and the static conformers in each state.

    x has the shape (groups, frames, copies, atoms, 3). conformers are dicts with id, energy
    (kcal/mol) and x.
    """
    groups, frames, copies, atoms, _ = x.shape
    x = x[:, int(discard * frames) :]
    frames = x.shape[1] - x.shape[1] % blocks
    x = x[:, :frames]
    flat = x.reshape(-1, atoms, 3)
    if len(conformers):
        known = np.array([c["x"] for c in conformers])
        if _changed_stereo(system, flat, known[0]):
            raise RuntimeError("The configuration of a double bond or stereocentre changed")
        if _turned_over(system, flat, known) > 0.01:
            raise RuntimeError("The force field turns a ligand over that has a fixed orientation")
    states = States(system, identity).fit(flat)
    wells, angles = states.assign(flat)
    keys, label = np.unique(wells, axis=0, return_inverse=True)
    label = label.reshape(groups * blocks, -1)
    share = np.array([np.bincount(row, minlength=len(keys)) for row in label]) / label.shape[1]
    population, error, by_group = averages(share, groups)

    members, weight = {}, np.zeros(len(conformers))
    if len(conformers):
        geometry = np.array([np.asarray(c["x"]) for c in conformers])
        energy = np.array([c["energy"] for c in conformers])
        copies_of = np.array([identity.degeneracy(g) for g in geometry])
        weight = copies_of * np.exp(-(energy - energy.min()) / (0.0019872 * temperature))
        weight /= weight.sum()
        found, turned = states.assign(geometry)
        for i, (key, good) in enumerate(zip(found, states.visited(turned))):
            members.setdefault(tuple(key.tolist()) if good else None, []).append(i)

    torsions = by_torsion(states, wells, angles, groups)
    rows, label = [], label.ravel()
    for k in np.argsort(-population, kind="stable"):
        inside = np.flatnonzero(label == k)
        mean, typical = states.mean(angles[inside])
        found = members.pop(tuple(keys[k].tolist()), [])
        rows.append(
            dict(
                state=keys[k].tolist(),
                torsions=np.degrees(mean).round(1).tolist(),
                population=float(population[k]),
                error=float(error[k]),
                groups=by_group[:, k].tolist(),
                blocks=share[:, k].round(6).tolist(),
                # Flexible molecules have tens of thousands of rare states, whose geometries nothing uses.
                x=flat[inside[typical]].tolist() if population[k] >= RARE else None,
                conformers=[conformers[i]["id"] for i in found],
                implicit_weight=float(weight[found].sum()),
            )
        )
    return dict(
        quartets=states.quartets,
        torsions=torsions,
        states=rows,
        # Conformers whose state never occurred in the simulation.
        unseen=[conformers[i]["id"] for ids in members.values() for i in ids],
        unseen_weight=float(sum(weight[ids].sum() for ids in members.values())),
        covered=float(sum(r["population"] for r in rows if r["conformers"])),
        largest_group_difference=float(np.ptp(by_group, axis=0).max()) if groups > 1 else None,
        largest_torsion_difference=(
            float(max((np.ptp(row["groups"], axis=0).max() for row in torsions), default=0))
            if groups > 1
            else None
        ),
        # Population that would have to move to make two groups equal, for the worst pair. With
        # many conformers, statistical noise contributes a large part of it.
        group_distance=(
            float(max(0.5 * np.abs(a - b).sum() for a in by_group for b in by_group))
            if groups > 1
            else None
        ),
    )


def typical(system, states, conformers, least=RARE, identity=None):
    """Populated states as conformers. Used if there is no method to optimize frames with.

    The geometry is the lowest known conformer of the state. If there is none, it is a typical frame
    of the simulation, with bonds and angles relaxed by MMFF94 and the torsions kept.
    """
    known, rows = {c["id"]: c for c in conformers}, []
    for state in states:
        if state["population"] < least:
            break
        inside = [known[i] for i in state["conformers"]]
        source = min(inside, key=lambda c: c["energy"], default=None)
        x = np.asarray(source["x"] if source else state["x"])
        x = x if source or identity is None else identity.oriented(x)
        clean = None if source else system.tidy(x)
        rows.append(
            dict(
                id=source["id"] if source else f"explicit-{len(rows) + 1:06}",
                x=(x if clean is None else clean).tolist(),
                **{k: state[k] for k in ("population", "error", "conformers", "implicit_weight")},
            )
        )
    return rows


def write(path, system, rows, solvent):
    """SDF of the conformers in solution, most populated first."""
    temp, quartets = path.with_suffix(".sdf.tmp"), coordinates(system)
    with Chem.SDWriter(str(temp)) as writer:
        for rank, row in enumerate(rows, 1):
            mol = system.at(np.asarray(row["x"]))
            mol.SetProp("_Name", row["id"])
            angles = np.degrees(dihedrals(np.asarray(row["x"]), quartets))
            props = dict(
                method="explicit",
                solvent=solvent,
                rank=rank,
                population=f"{row['population']:.4f}",
                error=f"{row['error']:.4f}",
                implicit_weight=f"{row['implicit_weight']:.4f}",
                torsions_deg=" ".join(f"{a:.0f}" for a in angles),
                geometry="search" if row["conformers"] else "simulation",
            )
            if "relative_kcal_mol" in row:
                props["relative_kcal_mol"] = f"{row['relative_kcal_mol']:.3f}"
            for k, v in props.items():
                mol.SetProp(k, str(v))
            writer.write(mol)
    temp.replace(path)
    if isinstance(system, Complex):
        text = [f"{100 * row['population']:.2f}% {row['id']}" for row in rows]
        write_structures(path.with_suffix(".xyz"), system.elements, [row["x"] for row in rows], text)


def _method_of_search(root):
    """Settings of quench() for the conformers of a search, which are those of its first stage.

    None if that is ORCA, which cannot optimize thousands of frames.
    """
    run = json.loads((root / "manifest.json").read_text())
    info = run["stages"][0]
    if info["method"] != "gfn2":
        return None
    info.setdefault("engine", engine("gfn2"))
    return dict(info=info, **{k: run["config"][k] for k in ("workers", "timeout")})


def weigh(
    root,
    system,
    identity,
    conformers,
    *,
    solvent,
    nanoseconds,
    optimizer="search",
    frames=MOST,
    **settings,
):
    """Simulate, analyse and write explicit.json and explicit.sdf to root. Returns a summary.

    optimizer holds the settings of quench() that describe the method of the conformers. "search"
    takes them from the search in root. At most this number of frames is optimized, and none if one
    of the two is zero or None.
    """
    root = Path(root)
    if optimizer == "search":
        optimizer = _method_of_search(root)
    ranked = sorted(conformers, key=lambda c: c["energy"])
    starts, misfits, able = [c["x"] for c in ranked], [], conformers
    if settings.get("topology"):
        fits = fitting(system, identity, settings["topology"], starts)
        misfits = [c["id"] for c, x in zip(ranked, fits) if x is None]
        starts = [x for x in fits if x is not None]
        able = [c for c in conformers if c["id"] not in misfits]  # the simulation can reach these
        if not starts:
            raise ValueError("The ligands have another arrangement in the topology than in all conformers")
    if system.adapts:  # random starts and relaxed frames get the bond lengths of the lowest conformer
        system = system.adapted(starts[0])
    simulate(
        root / "explicit", system, starts, solvent=solvent, nanoseconds=nanoseconds, **settings
    )
    x, mixing = load(root / "explicit")
    temperature = settings.get("temperature", 298.15)
    result = analyse(system, identity, x, able, temperature=temperature)
    result.update(solvent=solvent, misfits=misfits, **mixing)
    if settings.get("topology"):
        order = np.array(json.loads((root / "explicit" / "job.json").read_text())["order"])
        with np.load(root / "explicit" / "restart.npz") as last:
            used = 10 * last["lengths"] if "lengths" in last else ()
        later = x[:, x.shape[1] // 5 :]
        result["metal_bonds"] = compared(system, settings["topology"], order, later, used)
        result["without_torsion_terms"] = loose(system, settings["topology"], order)
    if optimizer and frames:
        optimizer = dict(optimizer, most=frames)
        result.update(quench(system, identity, x, conformers, optimizer, temperature=temperature))
        rows = result["conformers"]
    else:
        rows = typical(system, result["states"], able, identity=identity)
    _atomic(root / "explicit.json", result)
    write(root / "explicit.sdf", system, rows, solvent)
    major = [r for r in rows if r["population"] >= 0.01]
    spread = result["largest_group_difference"]
    text = (
        f"explicit ({solvent})  {len(major)} conformers above 1%, "
        f"{100 * result['covered']:.0f}% of the population was already known, "
        f"{result['round_trips']} round trips"
    )
    if spread is not None:
        text += (
            f", groups differ by up to {100 * spread:.0f}% in one conformer, "
            f"{100 * result['largest_torsion_difference']:.0f}% in one torsion "
            f"and {100 * result['group_distance']:.0f}% in total"
        )
    if result.get("failed", 0) > 0.01 * result.get("frames", 0):
        text += f". {result['failed']} of {result['frames']} frames could not be optimized"
    if misfits:
        text += (
            f". The topology does not fit {len(misfits)} of {len(conformers)} conformers at the metal, "
            "so their populations are not known"
        )
    strained = [
        f"{r['bond']} {r['simulation']:.2f} instead of {r['topology']:.2f}"
        for r in result.get("metal_bonds", [])
        if abs(r["simulation"] - r["topology"]) > STRAINED
    ]
    if strained:
        text += ". Bonds to the metal are not as long as in the topology (angstrom): " + ", ".join(strained)
    if result.get("without_torsion_terms"):
        text += (
            f". Ligands can turn about {', '.join(result['without_torsion_terms'])}, but the topology has no "
            "torsion terms there. Compare the main conformers with DFT before you use their populations"
        )
    if result["closest_copies"] < 4:
        text += ". Copies touched each other, so treat the result with care"
    keys = "solvent nanoseconds covered round_trips closest_copies".split()
    keys += ["largest_group_difference", "largest_torsion_difference", "group_distance"]
    return dict(method="explicit", text=text, distinct=len(major), **{k: result[k] for k in keys})


def _middle(system, geometries):
    """Index of the structure whose held ligands are turned least from those of all others.

    A ligand with a double bond to the metal can swing to both sides. Compared with a structure at one
    end of this range, one at the other end would seem to be another isomer.
    """
    if not len(system.torsions_held):
        return 0
    turned = np.array([system._turned(system._dihedrals(x, system.torsions_held)) for x in geometries])
    apart = np.abs(wrap((turned[:, None] - turned) * system.fold) / system.fold)
    return int(apart.max(axis=(1, 2)).argmin())


def _read(sdf, xyz, charge, new_bonds=True):
    """Molecule, identity rule and conformers of an SDF or, for a metal complex, an XYZ file."""
    if xyz:
        elements, geometries, comments = read_xyz(xyz, every=True)
        bonds, conformers = lasting(elements, geometries), []
        for i, (x, text) in enumerate(zip(geometries, comments), 1):
            own = re.fullmatch(r"(-?[\d.]+) kcal/mol ([^\s,]+)(, .*)?", text)  # written by the search
            name, energy = (f"{i}-{own[2]}", float(own[1])) if own else (str(i), 0.0)
            conformers.append(dict(id=name, energy=energy, x=x))
        first = Complex(perceive(elements, geometries[0], charge, bonds), new_bonds)

        def judged_by(k):
            """The complex with this structure as its input, and what it says about all others."""
            system = Complex(perceive(elements, geometries[k], charge, bonds), new_bonds) if k else first
            system.accepted = geometries
            return system, {i: issue for i, x in enumerate(geometries) if (issue := system.validated(x))}

        middle = _middle(first, geometries)
        system, issues = judged_by(middle)
        if issues:
            # A double bond can turn if the input twists it, so one of these may accept all structures.
            system = next((other for other, more in map(judged_by, issues) if not more), None)
        if system is None:
            k = min(issues)
            name, other = conformers[k]["id"], conformers[middle]["id"]
            raise ValueError(f"Structure {name} is no conformer of structure {other}: {issues[k]}")
        return system, ComplexIdentity(system), conformers
    mols = list(Chem.SDMolSupplier(str(sdf), removeHs=False))
    if not mols or any(m is None or not m.GetConformer().Is3D() for m in mols):
        raise ValueError("Expected 3D structures with explicit hydrogens")
    mol = Chem.Mol(mols[0])
    order = [[a.GetAtomicNum() for a in m.GetAtoms()] for m in mols]
    if any(o != order[0] or _bonds(m) != _bonds(mol) for o, m in zip(order, mols)):
        raise ValueError("All structures must be conformers with the same atom order")
    Chem.AssignStereochemistryFrom3D(mol)
    conformers = [
        dict(
            id=f"{i} {m.GetProp('_Name') if m.HasProp('_Name') else ''}".strip().replace(" ", "-"),
            energy=float(m.GetProp("energy_kcal_mol")) if m.HasProp("energy_kcal_mol") else 0.0,
            x=m.GetConformer().GetPositions(),
        )
        for i, m in enumerate(mols, 1)
    ]
    return Organic(mol), Identity(mol, merge_mirrors=True), conformers


def populations(
    output,
    sdf=None,
    *,
    xyz=None,
    charge=0,
    new_bonds=True,
    solvent="water",
    nanoseconds=10.0,
    method="gfn2",
    xtb="xtb",
    workers=1,
    timeout=600,
    **settings,
):
    """Weigh the conformers of one neutral molecule in an SDF, such as the result of a search.

    A metal complex comes from an XYZ file with one or more structures instead, and needs the setting
    topology. The conformers are first optimized with GFN2, to compare them with the minima of the
    simulation. If method is None, nothing is optimized. Then their energies are those of the search
    if it wrote the file. The energies only choose the starting structures and give implicit_weight.
    With new_bonds=False, a minimum in which a free donor atom or a C-H bond has bound to a metal does
    not count, unless the file has a structure with this bond. Use it after a search with
    --no-new-bonds.
    """
    if method not in ("gfn2", None):
        raise ValueError("method must be gfn2 or null")
    if (sdf is None) == (xyz is None):
        raise ValueError("Give either sdf or, for a metal complex, xyz")
    if charge:
        raise ValueError("Only neutral molecules and complexes can be simulated")
    if xyz and not settings.get("topology"):
        raise ValueError("A metal complex needs an AMBER topology, for example LIG_dry.prmtop")
    if sdf and (settings.get("topology") or not new_bonds):
        raise ValueError("The settings topology and new_bonds are only for metal complexes")
    system, identity, conformers = _read(sdf, xyz, charge, new_bonds)
    optimizer = None
    if method:
        source = dict(xyz=xyz, charge=charge) if xyz else dict(smiles=Chem.MolToSmiles(system.mol))
        options = Options(**source, refine=method, solvent=solvent, xtb=xtb)
        info = dict(backends.describe(method, options, system.elements), engine=engine(method))
        optimizer = dict(info=info, workers=workers, timeout=timeout)
        geometries = [c["x"] for c in conformers]
        ends = minima(system, geometries, **optimizer, frames=False, identity=identity)
        lost = [c["id"] for c, end in zip(conformers, ends) if "x" not in end]
        if lost:
            raise RuntimeError(f"GFN2 could not optimize these structures: {', '.join(lost)}")
        conformers = [
            dict(id=c["id"], energy=end["energy"], x=end["x"]) for c, end in zip(conformers, ends)
        ]
    root = Path(output).resolve()
    with _lock(root):
        return weigh(
            root,
            system,
            identity,
            conformers,
            solvent=solvent,
            nanoseconds=nanoseconds,
            optimizer=optimizer,
            **settings,
        )
