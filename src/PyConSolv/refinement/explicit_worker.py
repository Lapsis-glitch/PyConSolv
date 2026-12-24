"""Solute tempering of many copies of one molecule in one periodic solvent box.

Runs under an interpreter with OpenMM and NumPy, so it does not import PyConSolv:

    python explicit_worker.py JOB_DIRECTORY

One solvent box holds all copies, because a GPU needs a large system to be used well. Each copy
sits in its own cell, held there by a weak restraint on one atom, too far from the others to touch
them. Replica exchange with solute tempering (REST2) swaps scaling levels between the copies of one
group. Level l scales the torsion, charge and Lennard-Jones terms of a copy by l and its
interaction with the solvent by sqrt(l). The first levels are unscaled and give the results.

Files: job.json is the input, block-*.npz hold the unscaled copies, restart.npz the last state.
Units: nm, ps, dalton and kJ/mol.
"""

import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import openmm as mm
from openmm import app, unit

GAS_CONSTANT = 8.31446261815324e-3
CUTOFF, SWITCH = 0.9, 0.8
HOLD = 200.0  # restraint of the central atom of each copy, kJ/mol/nm^2
STIFF = 130.0  # for torsions that must not change, kJ/mol/rad^2, about that of a metal-carbon double bond
STRAIGHT = 160.0  # degrees, a torsion with three atoms more in line than this is held less and less
HYDROGEN_MASS = 3.0  # allows steps of 4 fs with constrained bonds to hydrogen
OVERLAP = 0.20  # solvent molecules closer than this to a solute atom are removed
DALTON_PER_NM3 = 1.66053907e-3  # in g/mL
# Iterations of the minimizer, steps to melt, compress and relax pure solvent, and samples of its
# volume every 250 steps.
CELL = dict(minimize=300, melt=10000, compress=5000, relax=15000, samples=40)
# The same for the full box, and the number of tries, 50 steps apart, to stop at the mean volume.
BOX = dict(minimize=500, heat=10000, relax=20000, samples=100, tries=400)
# Rounds of settle(), and samples of the bond lengths in each, 250 steps apart.
LENGTHS = dict(rounds=8, samples=10)
FURTHEST = 0.1  # nm by which settle() may shift an equilibrium length


# Parameters ----------------------------------------------------------------------------------


def _plain(values):
    return tuple(v._value if hasattr(v, "_value") else v for v in values)


def template(system):
    """Parameters of a one-molecule System as plain numbers, with an exactly integer charge."""
    out = dict(bonds=[], angles=[], torsions=[], particles=[], exceptions=[])
    out["mass"] = [system.getParticleMass(i)._value for i in range(system.getNumParticles())]
    out["constraints"] = [
        _plain(system.getConstraintParameters(i)) for i in range(system.getNumConstraints())
    ]
    for f in system.getForces():
        if isinstance(f, mm.HarmonicBondForce):
            out["bonds"] = [_plain(f.getBondParameters(i)) for i in range(f.getNumBonds())]
        elif isinstance(f, mm.HarmonicAngleForce):
            out["angles"] = [_plain(f.getAngleParameters(i)) for i in range(f.getNumAngles())]
        elif isinstance(f, mm.PeriodicTorsionForce):
            out["torsions"] = [_plain(f.getTorsionParameters(i)) for i in range(f.getNumTorsions())]
        elif isinstance(f, mm.NonbondedForce):
            n, m = f.getNumParticles(), f.getNumExceptions()
            out["particles"] = [_plain(f.getParticleParameters(i)) for i in range(n)]
            out["exceptions"] = [_plain(f.getExceptionParameters(i)) for i in range(m)]
        elif not isinstance(f, mm.CMMotionRemover):
            raise ValueError(f"Unsupported force {type(f).__name__}")
    charge = np.array([p[0] for p in out["particles"]])
    charge -= (charge.sum() - round(charge.sum())) / len(charge)
    out["particles"] = [(float(q), s, e) for q, (_, s, e) in zip(charge, out["particles"])]
    return out


def amber(prmtop):
    system = app.AmberPrmtopFile(str(prmtop)).createSystem(
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
        hydrogenMass=HYDROGEN_MASS * unit.dalton,
    )
    return template(system)


def tip3p():
    """Rigid TIP3P water with its usual geometry."""
    topology = app.Topology()
    residue = topology.addResidue("HOH", topology.addChain())
    atoms = [
        topology.addAtom(name, app.element.Element.getBySymbol(name[0]), residue)
        for name in ("O", "H1", "H2")
    ]
    topology.addBond(atoms[0], atoms[1])
    topology.addBond(atoms[0], atoms[2])
    water = template(app.ForceField("tip3p.xml").createSystem(topology, rigidWater=True))
    half = np.radians(104.52) / 2
    h = 0.09572 * np.array([[np.sin(half), np.cos(half), 0], [-np.sin(half), np.cos(half), 0]])
    return water, np.concatenate([np.zeros((1, 3)), h])


# Systems -------------------------------------------------------------------------------------


def compose(solute, copies, solvent, count, box, rigid=(), held=()):
    """System of `copies` solutes followed by `count` solvent molecules.

    Copy c is scaled through the global parameters q{c} = sqrt(level) and e{c} = level and the
    per-torsion value `level`. Torsions about the `rigid` bonds are never scaled, so that double
    bonds keep their configuration. Every entry of `held` has four atoms, an angle and a width in
    radians, and the number of equivalent orientations in a full turn. This torsion stays near the
    angle or an equivalent one, without any force within the width. A torsion changes fast close to a
    straight geometry and has no value there, so the hold on it fades away before.
    """
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*np.diag(box))
    bond, angle, fixed = mm.HarmonicBondForce(), mm.HarmonicAngleForce(), mm.PeriodicTorsionForce()
    scaled = mm.CustomTorsionForce("level*k*(1+cos(per*theta-phase))")
    for name in ("level", "k", "per", "phase"):
        scaled.addPerTorsionParameter(name)
    nonbonded = mm.NonbondedForce()
    nonbonded.setNonbondedMethod(nonbonded.PME)
    nonbonded.setCutoffDistance(CUTOFF)
    nonbonded.setUseSwitchingFunction(True)
    nonbonded.setSwitchingDistance(SWITCH)
    for c in range(copies):
        nonbonded.addGlobalParameter(f"q{c}", 1.0)
        nonbonded.addGlobalParameter(f"e{c}", 1.0)
    owner = [[] for _ in range(copies)]  # scaled torsions of each copy
    rigid = {frozenset(pair) for pair in rigid}
    for part, number in ((solute, copies), (solvent, count)):
        mine = part is solute
        for c in range(number):
            o = system.getNumParticles()
            for a, (mass, (q, sigma, eps)) in enumerate(zip(part["mass"], part["particles"])):
                system.addParticle(mass)
                if mine:
                    nonbonded.addParticle(0.0, sigma, 0.0)
                    nonbonded.addParticleParameterOffset(f"q{c}", o + a, q, 0, 0)
                    nonbonded.addParticleParameterOffset(f"e{c}", o + a, 0, 0, eps)
                else:
                    nonbonded.addParticle(q, sigma, eps)
            for i, j, length in part["constraints"]:
                system.addConstraint(o + i, o + j, length)
            for i, j, length, k in part["bonds"]:
                bond.addBond(o + i, o + j, length, k)
            for i, j, l, theta, k in part["angles"]:
                angle.addAngle(o + i, o + j, o + l, theta, k)
            for *atoms, per, phase, k in part["torsions"]:
                atoms = [o + a for a in atoms]
                if mine and frozenset(a - o for a in atoms[1:3]) not in rigid:
                    index = scaled.addTorsion(*atoms, [1.0, k, per, phase])
                    owner[c].append((index, atoms, (k, per, phase)))
                else:
                    fixed.addTorsion(*atoms, per, phase, k)
            for i, j, qq, sigma, eps in part["exceptions"]:
                if mine and (qq or eps):
                    index = nonbonded.addException(o + i, o + j, 0.0, sigma, 0.0)
                    nonbonded.addExceptionParameterOffset(f"e{c}", index, qq, 0, eps)
                else:
                    nonbonded.addException(o + i, o + j, qq, sigma, eps)
    anchor = mm.CustomExternalForce("0.5*hold*periodicdistance(x,y,z,x0,y0,z0)^2")
    anchor.addGlobalParameter("hold", HOLD)
    for name in ("x0", "y0", "z0"):
        anchor.addPerParticleParameter(name)
    sine = float(np.sin(np.radians(STRAIGHT)))
    kept = mm.CustomCompoundBondForce(
        4,
        f"0.5*{STIFF}*max(0,turn-room)^2*first^2*(3-2*first)*last^2*(3-2*last);"
        f"first=min(1,sin(angle(p1,p2,p3))/{sine});last=min(1,sin(angle(p2,p3,p4))/{sine});"
        "turn=min(off,period-off);off=away-period*floor(away/period);"
        "away=abs(dihedral(p1,p2,p3,p4)-wanted)",
    )
    for name in ("wanted", "room", "period"):
        kept.addPerBondParameter(name)
    for c in range(copies):
        for *atoms, wanted, room, fold in held:
            atoms = [c * len(solute["mass"]) + a for a in atoms]
            kept.addBond(atoms, [wanted, room, 2 * np.pi / fold])
    forces = dict(
        nonbonded=nonbonded, scaled=scaled, anchor=anchor, bond=bond, angle=angle, fixed=fixed
    )
    if held:
        forces["kept"] = kept
    for group, force in enumerate(forces.values()):
        force.setForceGroup(group)
        system.addForce(force)
    return system, forces, owner


def torsion_energy(solute, x, rigid=()):
    """Unscaled energy of the scaled torsions for coordinates x of shape (copies, atoms, 3)."""
    rigid = {frozenset(pair) for pair in rigid}
    terms = [t for t in solute["torsions"] if frozenset(t[1:3]) not in rigid]
    if not terms:
        return np.zeros(len(x))
    i, j, k, l = np.array([t[:4] for t in terms]).T
    per, phase, height = np.array([t[4:] for t in terms]).T
    a, b, c = x[:, j] - x[:, i], x[:, k] - x[:, j], x[:, l] - x[:, k]
    u, v = np.cross(a, b), np.cross(b, c)
    sine = (np.cross(u, v) * b).sum(-1) / np.linalg.norm(b, axis=-1)
    return (height * (1 + np.cos(per * np.arctan2(sine, (u * v).sum(-1)) - phase))).sum(1)


class Simulation:
    """A context with the levels of all copies."""

    def __init__(self, system, forces, owner, job, step, friction, seed, properties):
        self.forces, self.owner = forces, owner
        self.integrator = mm.LangevinMiddleIntegrator(job["temperature"], friction, step)
        self.integrator.setRandomNumberSeed(seed)
        self.context = mm.Context(system, self.integrator, *properties)
        self.levels = np.ones(len(owner))

    def nonbonded(self, levels, copies):
        for c in map(int, copies):
            self.context.setParameter(f"q{c}", float(np.sqrt(levels[c])))
            self.context.setParameter(f"e{c}", float(levels[c]))

    def apply(self, levels):
        """Set nonbonded and torsion terms of every copy whose level changes."""
        changed = np.flatnonzero(levels != self.levels)
        self.nonbonded(levels, changed)
        scaled = self.forces["scaled"]
        for c in changed:
            for index, atoms, terms in self.owner[c]:
                scaled.setTorsionParameters(index, *atoms, [float(levels[c]), *terms])
        if len(changed):
            scaled.updateParametersInContext(self.context)
        self.levels = np.array(levels, dtype=float)

    def positions(self):
        return self.context.getState(getPositions=True).getPositions(asNumpy=True)._value

    def volume(self):
        return self.context.getState().getPeriodicBoxVolume()._value

    def energy(self, groups):
        return self.context.getState(getEnergy=True, groups=groups).getPotentialEnergy()._value


def platform(name):
    """Platform and properties for a Context. auto takes the fastest one that works."""
    names = [name] if name != "auto" else ["CUDA", "HIP", "OpenCL", "CPU"]
    available = {mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())}
    for candidate in names:
        if candidate not in available:
            continue
        chosen = mm.Platform.getPlatformByName(candidate)
        properties = {} if candidate in ("CPU", "Reference") else {"Precision": "mixed"}
        try:
            probe = mm.System()
            probe.addParticle(1.0)
            mm.Context(probe, mm.VerletIntegrator(0.001), chosen, properties)
        except mm.OpenMMException:
            continue
        return chosen, properties
    raise RuntimeError(f"No working OpenMM platform among {', '.join(names)}")


# Preparation ---------------------------------------------------------------------------------


def rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q[:, 0] *= np.linalg.det(q)
    return q


def solvent_cell(solvent, geometry, density, edge, job, properties):
    """Equilibrated cubic box of pure solvent with about this edge. Returns molecules and edge."""
    rng = np.random.default_rng([job["seed"], 1])
    count = round(density / DALTON_PER_NM3 * edge**3 / sum(solvent["mass"]))
    side = int(np.ceil(count ** (1 / 3)))
    start = 1.25 * edge  # molecules on an expanded lattice cannot overlap badly
    sites = (np.stack(np.meshgrid(*[np.arange(side)] * 3), -1).reshape(-1, 3) + 0.5) * start / side
    sites = sites[rng.permutation(len(sites))[:count]]
    centred = geometry - geometry.mean(axis=0)
    x = np.concatenate([centred @ rotation(rng) + s for s in sites])
    system, forces, owner = compose(dict(solvent, torsions=[]), 0, solvent, count, [start] * 3)
    barostat = mm.MonteCarloBarostat(300.0, job["temperature"], 25)
    barostat.setRandomNumberSeed(job["seed"])
    system.addForce(barostat)
    box = Simulation(system, forces, owner, job, 0.002, 5.0, job["seed"], properties)
    box.context.setPositions(x)
    mm.LocalEnergyMinimizer.minimize(box.context, 50, CELL["minimize"])
    box.context.setVelocitiesToTemperature(job["temperature"], job["seed"])
    box.integrator.step(CELL["melt"])
    box.integrator.setStepSize(0.004)
    box.integrator.step(CELL["compress"])
    box.context.setParameter(barostat.Pressure(), 1.01325)
    box.integrator.step(CELL["relax"])
    volumes = []
    for _ in range(CELL["samples"]):
        box.integrator.step(250)
        volumes.append(box.volume())
    x = box.positions().reshape(count, -1, 3)
    length = box.volume() ** (1 / 3)
    x = x - np.floor(x.mean(axis=1, keepdims=True) / length) * length
    reached = count * sum(solvent["mass"]) * DALTON_PER_NM3 / np.mean(volumes)
    return x, length, float(reached)


def insert(solutes, solvent, box):
    """Solvent molecules that keep their distance from all solutes."""
    keep = np.ones(len(solvent), dtype=bool)
    for x in solutes:
        for atom in x:
            d = solvent - atom
            d -= np.round(d / box) * box
            keep &= ((d**2).sum(-1) > OVERLAP**2).all(axis=1)
    return solvent[keep]


def with_lengths(solute, wanted, lengths):
    """The solute with other equilibrium lengths (nm) for the bonds in wanted."""
    new = {frozenset(pair): float(length) for (*pair, _), length in zip(wanted, lengths, strict=True)}
    bonds = [(i, j, new.get(frozenset((i, j)), length), k) for i, j, length, k in solute["bonds"]]
    return dict(solute, bonds=bonds)


def settle(run, solute, copies, wanted):
    """Shift the equilibrium lengths of these bonds until their mean lengths in solution are as wanted.

    wanted has two atoms and a length for each bond. The non-bonded forces pull on these bonds, too.
    Without a shift, a bond to a metal can be some tenths of an angstrom too short. Returns the new
    equilibrium lengths in nm.
    """
    atoms, force = len(solute["mass"]), run.forces["bond"]
    i, j = np.array([pair for *pair, _ in wanted]).T
    target = np.array([length for *_, length in wanted])
    lengths = target.copy()
    for _ in range(LENGTHS["rounds"]):
        mean = np.zeros(len(wanted))
        for _ in range(LENGTHS["samples"]):
            run.integrator.step(250)
            x = run.positions()[: copies * atoms].reshape(copies, atoms, 3)
            mean += np.linalg.norm(x[:, i] - x[:, j], axis=-1).mean(axis=0) / LENGTHS["samples"]
        lengths = np.clip(lengths + target - mean, target - FURTHEST, target + FURTHEST)
        bonds = with_lengths(solute, wanted, lengths)["bonds"]
        for c in range(copies):
            for n, (a, b, length, k) in enumerate(bonds):
                force.setBondParameters(c * len(bonds) + n, c * atoms + a, c * atoms + b, length, k)
        force.updateParametersInContext(run.context)
    return lengths


def equilibrate(solute, solvent, geometry, job, starts, properties):
    """Build the full box and bring it to temperature and density."""
    rng = np.random.default_rng([job["seed"], 2])
    molecules, edge, density = solvent_cell(
        solvent, geometry, job["density"], job["spacing"], job, properties
    )
    shape = np.array(job["lattice"])
    cells = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1).reshape(-1, 3)
    copies, box = len(starts), shape * edge
    bulk = np.concatenate([molecules + c * edge for c in cells])
    anchors = (cells[:copies] + 0.5) * edge
    x = np.array(
        [(s - s[job["anchor"]]) @ rotation(rng) + a for s, a in zip(starts, anchors, strict=True)]
    )
    bulk = insert(x, bulk, box)
    count, atoms = len(bulk), len(solute["mass"])
    system, forces, owner = compose(
        solute, copies, solvent, count, box, job["rigid"], job["held"]
    )
    for c, a in enumerate(anchors):
        forces["anchor"].addParticle(c * atoms + job["anchor"], a)
    barostat = mm.MonteCarloBarostat(1.01325, job["temperature"], 25)
    barostat.setRandomNumberSeed(job["seed"])
    system.addForce(barostat)
    run = Simulation(system, forces, owner, job, 0.002, 10.0, job["seed"], properties)
    run.context.setPositions(np.concatenate([x.reshape(-1, 3), bulk.reshape(-1, 3)]))
    mm.LocalEnergyMinimizer.minimize(run.context, 50, BOX["minimize"])
    run.context.setVelocitiesToTemperature(job["temperature"], job["seed"])
    run.integrator.step(BOX["heat"])
    run.integrator.setFriction(1.0)
    run.integrator.setStepSize(0.004)
    lengths = settle(run, solute, copies, job["lengths"]) if job["lengths"] else []
    run.integrator.step(BOX["relax"])
    volumes = []
    for _ in range(BOX["samples"]):
        run.integrator.step(250)
        volumes.append(run.volume())
    mean = np.mean(volumes)
    for _ in range(BOX["tries"]):  # production has a fixed volume, so stop close to the mean
        if abs(run.volume() / mean - 1) < 5e-4:
            break
        run.integrator.step(50)
    state = run.context.getState(getPositions=True, getVelocities=True)
    box = np.diag(np.array(state.getPeriodicBoxVectors()._value))
    x = state.getPositions(asNumpy=True)._value
    return dict(
        x=x,
        v=state.getVelocities(asNumpy=True)._value,
        box=box,
        anchors=(cells[:copies] + 0.5) * box / shape,
        slot=np.arange(copies) % len(job["ladder"]),
        blocks=0,
        lengths=np.array(lengths),
        solvent_density=density,
        molecules=count,
        density=(copies * sum(solute["mass"]) + count * sum(solvent["mass"]))
        * DALTON_PER_NM3
        / np.prod(box),
    )


# Production ----------------------------------------------------------------------------------


def exchange(run, solute, x, slot, ladder, job, rng, first, tally):
    """Try to swap neighbouring levels within each group of copies. Returns the new levels.

    The energies come from the same context with the other levels set, so interactions between
    copies and with the solvent are exact.
    """
    levels, kt = ladder[slot], GAS_CONSTANT * job["temperature"]
    torsion = torsion_energy(solute, x, job["rigid"])
    now = None
    size = len(ladder)
    for start in range(0, len(slot), size):
        place = np.empty(size, dtype=int)
        place[slot[start : start + size]] = np.arange(start, start + size)
        for i in range(first, size - 1, 2):
            a, b = place[i], place[i + 1]
            tally[0, i] += 1
            if ladder[i] != ladder[i + 1]:
                if now is None:
                    now = run.energy({0})
                trial = levels.copy()
                trial[[a, b]] = levels[[b, a]]
                run.nonbonded(trial, (a, b))
                after = run.energy({0})
                delta = after - now + ((trial - levels) * torsion)[[a, b]].sum()
                if delta > 0 and rng.random() >= np.exp(-delta / kt):
                    run.nonbonded(levels, (a, b))
                    continue
                levels, now = trial, after
            tally[1, i] += 1
            slot[a], slot[b] = i + 1, i
            place[i], place[i + 1] = b, a
    return levels


def apart(a, b, box):
    """All distances between two sets of points in a periodic box."""
    d = a[:, None] - b
    d -= np.round(d / box) * box
    return np.sqrt((d**2).sum(-1))


def closest(x, anchors, box, enough=1.0):
    """Smallest distance between atoms of different copies, or a lower limit for it above enough.

    Each copy lies in a sphere around its anchor. Only atoms close to the sphere of another copy are
    compared, because the distances between all atoms of large solutes take longer than the dynamics.
    """
    i, j = np.triu_indices(len(x), 1)
    if not len(i):
        return box.min()
    reach = np.linalg.norm(x - anchors[:, None], axis=-1).max(axis=1)
    limit = apart(anchors, anchors, box)[i, j] - reach[i] - reach[j]
    if limit.min() >= enough:
        return limit.min()
    best = enough
    for k in np.argsort(limit):
        if limit[k] >= best:
            break
        a, b = (
            x[one][apart(x[one], anchors[[other]], box)[:, 0] < reach[other] + best]
            for one, other in ((i[k], j[k]), (j[k], i[k]))
        )
        if len(a) and len(b):
            best = min(best, apart(a, b, box).min())
    return best


def abandoned():
    """Has the program that started this one been killed? A resumed run would then collide."""
    caller = os.environ.get("PYCONSOLV_CALLER")
    return caller is not None and os.getppid() != int(caller)


def produce(root, solute, solvent, job, state, properties):
    copies, atoms, ladder = len(state["slot"]), len(solute["mass"]), np.array(job["ladder"])
    cold = int((ladder == 1).sum())
    system, forces, owner = compose(
        solute, copies, solvent, state["molecules"], state["box"], job["rigid"], job["held"]
    )
    # The correction for cut-off dispersion only shifts the energy at constant volume.
    forces["nonbonded"].setUseDispersionCorrection(False)
    for c, a in enumerate(state["anchors"]):
        forces["anchor"].addParticle(c * atoms + job["anchor"], a)
    done, seed = int(state["blocks"]), job["seed"] + 1000 * (int(state["blocks"]) + 1)
    run = Simulation(system, forces, owner, job, 0.004, 1.0, seed, properties)
    run.context.setPositions(state["x"])
    run.context.setVelocities(state["v"])
    rng, slot = np.random.default_rng([job["seed"], 3, done]), state["slot"].copy()
    run.apply(ladder[slot])
    frames = job["frames"]
    for block in range(done, job["blocks"]):
        clock = time.perf_counter()
        kept = np.zeros((frames, copies // len(ladder) * cold, atoms, 3), dtype=np.float32)
        slots, tally = np.zeros((frames, copies), dtype=np.int16), np.zeros((2, len(ladder)))
        gap = np.zeros(frames)  # distance between the closest atoms of two copies
        for k in range(frames):
            if abandoned():
                sys.exit("Stopped, because the calling program is gone")
            run.integrator.step(job["stride"])
            x = run.positions()[: copies * atoms].reshape(copies, atoms, 3)
            if not np.isfinite(x).all():
                raise RuntimeError("The simulation became unstable")
            gap[k] = closest(x, state["anchors"], state["box"])
            slots[k] = slot
            order = np.argsort(slot + len(ladder) * (np.arange(copies) // len(ladder)))
            chosen = order.reshape(-1, len(ladder))[:, :cold].ravel()
            kept[k] = x[chosen]
            if ladder[-1] != 1:
                run.apply(exchange(run, solute, x, slot, ladder, job, rng, k % 2, tally))
        last = run.context.getState(getPositions=True, getVelocities=True)
        state.update(
            x=last.getPositions(asNumpy=True)._value,
            v=last.getVelocities(asNumpy=True)._value,
            slot=slot.copy(),
            blocks=block + 1,
        )
        seconds = time.perf_counter() - clock
        record = dict(slot=slots, tally=tally, gap=gap, seconds=seconds)
        save(root / f"block-{block:04}.npz", x=kept, **record)
        save(root / "restart.npz", **state)
        length = frames * job["stride"] * 4e-6
        print(
            f"block {block + 1}/{job['blocks']}, {length:.2f} ns, "
            f"{length / seconds * 86400:.0f} ns/day",
            flush=True,
        )


def save(path, **arrays):
    """Write completely or not at all."""
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def main(folder):
    root = Path(folder).resolve()
    job = json.loads((root / "job.json").read_text())
    solute = amber(root / job["solute"])
    if job["solvent"]:
        solvent = amber(root / job["solvent"])
        crd = app.AmberInpcrdFile(str((root / job["solvent"]).with_suffix(".inpcrd")))
        geometry = np.array(crd.positions.value_in_unit(unit.nanometer))
    else:
        solvent, geometry = tip3p()
    properties = platform(job["platform"])
    restart = root / "restart.npz"
    if restart.exists():
        with np.load(restart) as stored:
            state = {k: stored[k] if stored[k].ndim else stored[k].item() for k in stored.files}
    else:
        starts = np.load(root / "starts.npy") / 10
        state = equilibrate(solute, solvent, geometry, job, starts, properties)
        state["platform"] = properties[0].getName()
        save(restart, **state)
        print(f"{len(state['x'])} atoms, density {state['density']:.3f} g/mL", flush=True)
    solute = with_lengths(solute, job["lengths"], state["lengths"])
    produce(root, solute, solvent, job, state, properties)


if __name__ == "__main__":
    main(sys.argv[1])
