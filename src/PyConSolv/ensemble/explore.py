"""Multilevel conformer search on an xTB surface.

Every proposal passes a funnel of rising cost:

    torsion move or embedding -> force-field clean-up -> new at that level? -> one xTB energy
    -> likely to end inside the window? -> xTB optimization -> new minimum?

Starts that promise less than new proposals would bring wait until those become less productive.
Proposal operators compete for a budget counted in xTB energy or gradient evaluations, the unit in
which CREST reports its own cost. A force-field clean-up counts as one evaluation. All random choices
are made in the calling process and batches are merged in order, so the result does not depend on the
number of workers.

Units: angstrom, kcal/mol, radians.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import partial
import multiprocessing
import os
import signal
import threading

import numpy as np
from rdkit import Chem, DistanceGeometry
from rdkit.Chem import rdDistGeom
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from scipy.special import ndtri

from PyConSolv.sampling.molecule import wrap
from . import backends
from .identity import DistanceIndex
from .optimizer import Transfer, first_gain, minimize, pulled, starting_hessian
from .pairs import PairModel
from .search import Numberings, Organic
from .surface import BOHR, Crash, limit_threads, open_surface

# How far a torsion may drift, in degrees, while the force field cleans up a proposal, after a first
# step of at most five. FREE goes to the force-field minimum, where duplicates are recognized without
# any xTB call. Only half of the GFN2 minima of a glycol in water survive that, but 96% survive with
# the HELD limit. In metal complexes, even HELD proposals lose minima with short contacts, so they are
# only freed from clashes where this is possible.
FREE, HELD = None, 10.0
# Held torsions can keep a clash alive. A proposal whose strain remains this far above the lowest one,
# in kcal/mol, is cleaned up again with twice this room and then with four times. Each round starts
# where the last one ended, so its torsions can turn much further in total.
STRAIN = 15.0
FORCE_FIELD_COST = 1.0  # one force-field clean-up in units of one xTB evaluation
PARENT_WINDOW = 6.0  # minima this far above the lowest one can still seed moves
# Starts whose torsions all lie this close to a known minimum end up there again 19 times out of 20.
SAME_BASIN = np.radians(25)
SAME_START = np.radians(30)  # the same for an earlier start and what the force field made of it
AGAIN = 0.05  # chance that such a start gives a new minimum after all
LEFT = np.radians(40)  # a start with a torsion that changed by more has relaxed to other wells
# Watched optimizations end when the next step leads to a known minimum. The limits for the energy and the
# RMSD are those for two equal conformers, and the ends of groups such as CH3 may be this far apart, in
# angstrom. In 971 recorded optimizations of four complexes, this saved 15 to 27% of the evaluations on
# known minima compared with a test of the present structure, and it ended none of the 495 that led to a
# new one. A harder test took all minima but its own as known for each of 298 optimizations of a nickel
# and a palladium complex. 21 of them then ended at another minimum, but each of the 18 low minima was
# still reached by others. Conditions that avoid half of these cases take 10% more evaluations. Without
# the limit for the ends, searches missed minima that differ by the turn of a methyl group.
SAME_END = 0.5
# They also end if they stay too high. After a step that promises to lower the energy by p kcal/mol,
# it fell by less than this factor times the square root of p in 99% of 4,900 recorded steps. In a test
# with six complexes, 369 optimizations that had ended for this reason were continued. 18 of them came
# down to the window of 3 kcal/mol, all of them to minima that the search had found from other starts.
DEPTH = 30.0
# A search that finds nothing more goes on with these limits reduced by the first factor, because
# some minima lie closer together, but not below the second.
CLOSER, CLOSEST = 0.6, 0.3
CANDIDATES = 4  # moves drawn for each one that is used; the pair model selects them
LEAST, MOST = 0.02, 0.9  # limits for the chance of success that an optimization needs
# An optimization ends early at an unwanted bond to a metal if the bond is shorter than the limit for the
# final structure by this many angstrom and the next step promises at most this many kcal/mol.
CLEAR, SETTLED = 0.2, 0.5
# What an operator promises fades by the first factor with each batch of its own and by the second with
# each batch of another one. Operators that were poor early on are therefore tried again. The pair
# model improves with the amount of data, and a trial is cheap because poor starts only wait.
KEEP, STALE = 0.6, 0.95
# A search for a complex first computes the Hessian of its input's minimum with the method of the search if
# that takes no more than this share of the budget. Optimizations that start with it need half as many
# evaluations as with the Hessian of UFF. The atoms are moved by the second number, in bohr.
WORTH, SHAKE = 0.1, 0.02
RETRY = 1.25  # the pair model gets another try whenever its data have grown by this factor

# Name: proposal method, drift limit, proposals per batch. Tried once in this order.
OPERATORS = {
    "explore": ("explore", FREE, 128),
    "embed": ("embed", FREE, 64),
    "ring": ("ring", FREE, 96),
    "contact": ("contact", FREE, 96),
    "segment": ("segment", FREE, 96),
    "kick": ("kick", FREE, 96),
    "pair": ("pair", HELD, 32),
    "segment_held": ("segment", HELD, 32),
    "kick_held": ("kick", HELD, 32),
    "contact_held": ("contact", HELD, 32),
    "ring_held": ("ring", HELD, 32),
    "place": ("place", FREE, 64),
    "place_held": ("place", HELD, 32),
    "pull": ("pull", HELD, 16),
}

# Proposals that are a changed copy of a known structure. Those called "copy" come from a GFN2 minimum of a
# complex, the others from a minimum of the force field or, for organic molecules, from either.
MOVED = "move", "copy"

_worker = {}
STOPS = signal.SIGINT, signal.SIGTERM


# Work done in the worker processes ----------------------------------------------------------


def _exit(*_):
    backends.stop_all()
    os._exit(1)


def _follow_parent():
    """Exit when the calling process is gone. Idle pool workers would otherwise stay forever."""
    multiprocessing.parent_process().join()
    _exit()


def _start(system, info, timeout, known=None):
    """known is a minimum and its Hessian, in atomic units."""
    if multiprocessing.parent_process():
        threading.Thread(target=_follow_parent, daemon=True).start()
        # An exception, such as that of the handler from __main__, would only end the present job. The
        # worker would go on, and a pool that ends because another worker has died would wait for it.
        for number in STOPS:
            signal.signal(number, _exit)
    limit_threads()
    os.environ.update(backends.single_thread())  # for libraries that are loaded later
    if not isinstance(system, Organic):  # a molecule
        system = Organic(system)
    _worker.update(
        system=system,
        contacts=Contacts(system),
        surface=lambda: open_surface(info, system.elements, timeout),
        transfer=known and Transfer(system.internal(known[0]), *known, system.contact_hessian),
    )


@contextmanager
def _undisturbed():
    """Let an interrupt wait until the workers have started.

    Its exception would be lost in the middle of a fork, or Python would forget the workers that it has
    already started and wait for them in the end. Blocking the signals is not enough, because another
    thread can receive them for this one.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    here, waiting = os.getpid(), []

    def wait(number, _):
        if os.getpid() != here:  # a new worker that has not called _start yet
            os._exit(1)
        waiting.append(number)

    before = {number: signal.signal(number, wait) for number in STOPS}
    try:
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, signal.SIG_DFL if handler is None else handler)
    if waiting:
        signal.raise_signal(waiting[0])


@contextmanager
def started(workers, *start):
    """A pool of workers that have called _start. All of them end at once if anything goes wrong."""
    pool = ProcessPoolExecutor(workers, initializer=_start, initargs=start)
    _one_after_the_other(pool._call_queue._reader)
    try:
        with _undisturbed():
            pool.submit(int)  # starts all workers
        yield pool
    except BaseException:
        _end(pool)
        raise
    pool.shutdown()


def _one_after_the_other(connection):
    """Let two threads close a connection at the same time.

    _end does so while the pool closes it as well. The second one would fail then, and the thread that
    feeds the pool would forget that it has to stop. Python would wait for it forever in the end.
    """
    lock, close = threading.Lock(), connection.close

    def guarded():
        with lock:
            close()

    connection.close = guarded


def _end(pool):
    """End a pool without waiting for its jobs.

    Python 3.10 waits forever if the workers of a pool end while it sends them a large job, after
    Ctrl+C or because the system has killed one of them for lack of memory. Its thread is stuck then
    in a pipe that nobody reads, until the reading end in this process is closed as well.
    """
    workers, queue, thread = pool._processes, pool._call_queue, pool._executor_manager_thread
    pool.shutdown(wait=False, cancel_futures=True)
    queue._reader.close()
    left = [thread] if thread else list(workers.values())  # no thread if not all workers could start
    for stop in ("terminate", "kill"):  # the first one also ends the programs that a worker has started
        for worker in list(workers.values()):
            getattr(worker, stop)()
        for one in left:
            one.join(5)
        if not any(one.is_alive() for one in left):
            return


def _settle(job, limit=np.inf):
    """Build a proposal and clean it up. Returns geometry, force-field energy and strain, or None.

    The energy is only given for a force-field minimum. Held torsions may drift further as long as
    the strain is above the limit. In complexes, the force field is not used for proposals with held
    torsions if a soft repulsion is enough to remove their clashes.
    """
    kind, start, drift = job
    system = _worker["system"]
    if kind == "copy":  # it keeps the bond lengths and angles that GFN2 has given its parent
        system = system.adapted(start)
    if kind == "embed":
        start = system.embed(start)
    elif kind == "contact":
        start = _worker["contacts"].propose(np.random.default_rng(start))
    if start is not None and drift is not FREE and system.gentle:
        x, limit = system.parted(start), np.inf
        if x is not None and not system.crowded(x) and not system.validated(x):
            return x, None, np.inf
    x = None if start is None else system.tidy(start)
    if drift is not FREE:
        for room in (drift, 2 * drift, 4 * drift):
            x = None if x is None else system.tidy(x, room, steps=system.steps)
            if x is None or system.strain(x) <= limit:
                break
    if x is None or system.validated(x):
        return None
    if drift is not FREE:
        return x, None, system.strain(x)
    result = system.relax(x, steps=system.settling)
    if result.reason or system.validated(result.x):
        return None
    return result.x, result.energy, system.strain(result.x)


def _hessian(x, h=0.003):
    """Starting Hessian for the optimizer at x (bohr), from a known minimum or from the force field.

    The error of MMFF94 against GFN2 is 10 to 30%. It costs about a third of an xTB evaluation and
    saves two on average.
    """
    system, flat = _worker["system"], (x * BOHR).ravel()
    if _worker.get("transfer"):
        return _worker["transfer"](system.internal(x), x)
    field = system.curvature(x * BOHR)

    def gradient(positions):
        field.CalcEnergy(positions)  # CalcGrad alone would use the distances of the last geometry
        return np.array(field.CalcGrad(positions))

    middle = gradient(flat.tolist())
    rows = [(gradient(p.tolist()) - middle) / h for p in flat + h * np.eye(flat.size)]
    cartesian = 0.5 * (np.array(rows) + np.transpose(rows)) * BOHR**2 / backends.HARTREE
    return starting_hessian(system.internal(x), x, cartesian)


def _energy(x):
    """xTB energy, gradient (atomic units) and forecast energy change, or None after a failure."""
    x = np.asarray(x) / BOHR
    try:
        energy, gradient = _worker["surface"]()(x)
        internal = _worker["system"].internal(x)
        gain = first_gain(internal, x, energy, gradient, _hessian(x))
    except Crash as error:
        return dict(crash=str(error))
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        return None
    return dict(
        energy=energy * backends.HARTREE,
        gradient=np.round(gradient, 9).tolist(),
        gain=float(gain) * backends.HARTREE,
    )


class Watch:
    """Tells when an optimization will not find anything new.

    It either approaches a known minimum, or it will end above the ceiling.
    """

    def __init__(self, identity, ceiling, minima):
        self.identity, self.ceiling = identity, ceiling
        self.energies = np.array([m["energy"] for m in minima])
        self.geometries = np.array([m["x"] for m in minima])
        self.radii = np.array([self._radii(x) for x in self.geometries])
        kept = np.array(identity._keep)
        self.groups = {}  # position of an atom in `kept` -> all atoms of the symmetric group on it
        for k, atom in enumerate(kept):
            ends = list(identity._dropped.get(atom, ()))
            if len(ends) > 2:
                self.groups[k] = ends + [i for end in ends for i in identity._dropped.get(end, ())]

    def _radii(self, x):
        """Sorted distances from the centre. Their deviation is at most the RMSD of two structures."""
        return np.sort(np.linalg.norm(self.identity._coords(x), axis=1))

    def __call__(self, energy, change, target):
        """What to note about an optimization that can end here, or None.

        It has reached this energy, and the next step promises the change and leads to the target.
        """
        x, energy, change = target * BOHR, energy * backends.HARTREE, change * backends.HARTREE
        if energy - DEPTH * np.sqrt(max(-change, 0.0)) > self.ceiling:
            return dict(stopped="high", energy=energy)
        # An optimization cannot end in a minimum that it has already passed.
        ahead = np.abs(energy + change - self.energies) < Archive.TOLERANCE
        near = np.flatnonzero(ahead & (energy > self.energies - 0.1))
        if len(near):
            apart = np.sqrt(((self.radii[near] - self._radii(x)) ** 2).mean(axis=1))
            for j in near[apart <= self.identity.rmsd]:
                if self._alike(self.geometries[j], x):
                    return dict(stopped="known", energy=float(self.energies[j]), like=int(j))
        return None

    def _alike(self, known, x):
        """Is x this close to a known minimum, with all symmetric groups in the same orientation?"""
        rule, kept = self.identity, self.identity._keep
        a, b = rule._coords(known), rule._coords(x)
        known, x = known - known[kept].mean(axis=0), x - x[kept].mean(axis=0)
        for maps, sign in ((rule._proper, 1.0), (rule._improper, -1.0)):
            maps = rule._possible(a, b, maps)
            for m in maps[rule._matches(sign * a, b[maps])]:
                rotation, _ = Rotation.align_vectors(b[m], sign * a)
                y = rotation.apply(sign * known)
                if all(self._same_ends(y[g], x[self.groups[m[k]]]) for k, g in self.groups.items()):
                    return True
        return False

    @staticmethod
    def _same_ends(a, b):
        return cdist(a, b).min(axis=1).max() <= SAME_END


def _relax(job, watch=None):
    """xTB minimum and the evaluations spent on it.

    Without convergence there is no energy. If the minimum is another compound, `issue` tells why. If
    the optimization has been ended, `stopped` does.
    """
    x, energy, gradient = job
    first = energy / backends.HARTREE, np.asarray(gradient)
    return _optimized(partial(minimize, first=first), x, watch)


def _pull(job, watch=None):
    """The same after a spring has pulled two atoms to a distance in angstrom."""
    x, atoms, length = job
    return _optimized(partial(pulled, atoms=atoms, length=length / BOHR), x, watch)


def _optimized(optimizer, x, watch):
    system, surface, x = _worker["system"], _worker["surface"](), np.asarray(x) / BOHR

    def stop(x, energy, change, target):
        if system.collapsed(x * BOHR):
            return dict(stopped="collapse")
        # Many contacts on the way open again.
        if abs(change) * backends.HARTREE < SETTLED and system.overbound(x * BOHR, CLEAR):
            return dict(stopped="new_bond")
        return watch and watch(energy, change, target)
    try:
        x, energy, converged = optimizer(
            system.internal(x),
            surface,
            x,
            hessian=_hessian(x),
            limit=system.patience,
            stop=stop if system.watched else None,
        )
    except Crash as error:
        return dict(evaluations=surface.evaluations, crash=str(error))
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        converged = False
    result = dict(evaluations=surface.evaluations)
    if converged:
        result.update(energy=energy * backends.HARTREE, x=(x * BOHR).tolist())
        if isinstance(converged, dict):
            result.update(converged)
        issue = system.validated(x * BOHR)
        if issue:
            result.update(issue=issue)
    return result


def _slopes(job):
    """Changes of the gradient with the position of one atom, or None after a failure. Atomic units."""
    x, atom = np.asarray(job[0]), job[1]
    surface, out = _worker["surface"](), []
    try:
        for axis in range(3):
            move = np.zeros_like(x)
            move[atom, axis] = SHAKE
            ahead, behind = surface(x + move)[1], surface(x - move)[1]
            out.append(np.round((ahead - behind).ravel() / (2 * SHAKE), 7).tolist())
    except Crash as error:
        return dict(crash=str(error))
    except (RuntimeError, ValueError):
        return None
    return out


def _minimum(x):
    """Minimum that a geometry leads to, with all evaluations spent on it."""
    first = _energy(x)
    if first is None or "crash" in first:
        return dict(first or {}, evaluations=1)
    end = _relax((x, first["energy"], first["gradient"]))
    return dict(end, evaluations=end["evaluations"] + 1)


class Contacts:
    """Distance geometry with imposed contacts, to propose folded structures directly.

    Closing a hydrogen-bonded ring needs several torsions to change together, which moves of single
    torsions rarely achieve. Contacts are X-H...Y pairs or, without a donor, heavy atoms in contact.
    In complexes, half of the proposals first bind a free donor atom to the metal.
    """

    def __init__(self, system):
        self.system, mol = system, system.mol
        self.mol, self.bounds = system.bounds()
        self.loose = system.bounds(loose=True)[1] if system.sphere_freedom else None
        path = Chem.GetDistanceMatrix(mol)
        atoms = [(a.GetIdx(), a.GetAtomicNum()) for a in mol.GetAtoms()]
        acceptors = [i for i, z in atoms if z in (7, 8, 9, 16)]
        donors = [i for i, z in atoms if z == 1 and self._polar(mol.GetAtomWithIdx(i))]
        self.pairs = [(h, y, 1.6, 2.4) for h in donors for y in acceptors if path[h, y] >= 4]
        if not self.pairs:
            heavy = [i for i, z in atoms if z > 1]
            self.pairs = [
                (i, j, 3.3, 4.2) for i in heavy for j in heavy if i < j and path[i, j] >= 5
            ]

    @staticmethod
    def _polar(hydrogen):
        return hydrogen.GetNeighbors()[0].GetAtomicNum() in (7, 8, 16)

    def propose(self, rng):
        """One embedded structure, or None if the contacts cannot be met together."""
        loose = self.loose is not None and rng.random() < 0.5
        bounds, used = (self.loose if loose else self.bounds).copy(), set()
        wanted = 1 + int(rng.choice(3, p=(0.4, 0.4, 0.2)))
        pairs = [self.pairs[k] for k in rng.permutation(len(self.pairs))]
        if self.system.arms and rng.random() < 0.5:
            pairs = [self.system.arms[k] for k in rng.permutation(len(self.system.arms))] + pairs
        for a, b, low, high in pairs:
            if a in used:
                continue
            used.add(a)
            i, j = min(a, b), max(a, b)
            bounds[i, j] = min(bounds[i, j], high)
            bounds[j, i] = max(min(bounds[j, i], low), 1.5)
            if len(used) == wanted:
                break
        if not DistanceGeometry.DoTriangleSmoothing(bounds):
            return None
        params = rdDistGeom.ETKDGv3()
        params.randomSeed = int(rng.integers(1, 2**31 - 1))
        params.useExpTorsionAnglePrefs = bool(rng.random() < 0.5)
        params.useRandomCoords = True
        params.maxIterations = 5
        params.embedFragmentsSeparately = False
        params.SetBoundsMat(bounds)
        mol = Chem.Mol(self.mol)
        if rdDistGeom.EmbedMolecule(mol, params) < 0:
            return None
        return self.system.oriented(mol.GetConformer().GetPositions())


# Search state in the calling process --------------------------------------------------------


class Archive:
    """Distinct minima with their lowest energy and the number of times each was reached."""

    TOLERANCE = 0.5  # kcal/mol, structures further apart in energy are never merged

    def __init__(self, identity):
        self.identity, self.index, self.rows = identity, DistanceIndex(identity), []
        self.energies = np.zeros(64)
        self.floor = np.inf

    def find(self, energy, x):
        """Index of the class of a structure, or None."""
        n = len(self.rows)
        near = np.flatnonzero(np.abs(self.energies[:n] - energy) < self.TOLERANCE)
        for j in self.index.candidates(x, n, near):
            if self.identity.equivalent(self.rows[j]["x"], x):
                return j
        return None

    def add(self, energy, x, **info):
        """Return the class index and whether it is new."""
        n, j = len(self.rows), self.find(energy, x)
        if j is not None:
            row = self.rows[j]
            row["seen"] += 1
            if energy < row["energy"] - 1e-6:
                row.update(energy=energy, x=x)
                self.index.add(x, j)
                self.energies[j] = energy
                self.floor = min(self.floor, energy)
            return j, False
        if n == len(self.energies):
            self.energies = np.concatenate([self.energies, np.zeros(n)])
        self.rows.append(dict(energy=energy, x=x, seen=1, **info))
        self.energies[n] = energy
        self.floor = min(self.floor, energy)
        self.index.add(x)
        return n, True

    def low(self, window):
        """Indices of the minima up to `window` above the lowest one, by energy."""
        energies = self.energies[: len(self.rows)]
        order = np.argsort(energies, kind="stable")
        return order[energies[order] <= self.floor + window]


class Torus:
    """Angles of many structures, to find the most similar one by the largest difference."""

    def __init__(self, size):
        self.size, self.count, self.fresh = size, 0, []
        self._trees = []  # each holds at least twice as many points as the next one

    @staticmethod
    def _inside(points):
        points = np.mod(points, 2 * np.pi)
        return np.where(points >= 2 * np.pi, 0.0, points)  # after rounding

    def add(self, points):
        self.fresh.append(self._inside(points))
        self.count += len(points)

    def trees(self):
        """Search trees of all points, in the order of their arrival."""
        if self.fresh and self.size:
            points, self.fresh = np.concatenate(self.fresh), []
            while self._trees and self._trees[-1].n < 2 * len(points):
                points = np.concatenate([self._trees.pop().data, points])
            self._trees.append(cKDTree(points, boxsize=2 * np.pi))
        return self._trees

    def latest(self, since):
        """The stored points with this index and later ones."""
        parts, start = [np.zeros((0, self.size))], self.count
        for tree in reversed(self.trees()):
            start -= tree.n
            parts.append(tree.data[max(0, since - start) :])
            if start <= since:
                break
        return np.concatenate(parts[::-1])

    def distance(self, points, known=None, since=0):
        """Distance of each point to the nearest stored one, at most pi.

        If the distances to the first `since` stored points are known, only the later ones are
        searched.
        """
        nearest = np.full(len(points), np.pi) if known is None else known.copy()
        if not self.size or not len(points) or since == self.count:
            return nearest
        points = self._inside(np.asarray(points))
        later = [cKDTree(self.latest(since), boxsize=2 * np.pi)] if since else self.trees()
        for tree in later:
            # A low limit makes the search faster, so points with similar limits go together
            for part in np.array_split(np.argsort(nearest), 8):
                if len(part):
                    limit = nearest[part[-1]]
                    found = tree.query(points[part], p=np.inf, distance_upper_bound=limit)[0]
                    nearest[part] = np.minimum(nearest[part], found)
        return nearest

    def near(self, points, limit):
        """Whether a stored point lies closer than the limit, for each point."""
        close = np.zeros(len(points), bool)
        points = self._inside(np.asarray(points))
        for tree in self.trees():
            rest = np.flatnonzero(~close)
            if len(rest):
                found = tree.query(points[rest], p=np.inf, distance_upper_bound=limit)[0]
                close[rest] = found < limit
        return close


class Forecast:
    """Judges starts of one kind by what became of the earlier ones."""

    MEMORY, NEAR, FEWEST = 400, 20, 16

    def __init__(self):
        self.rows = []  # energy, forecast gain, actual energy change, distance to a known basin, new?
        self.costs = []  # energy and evaluations, with failed optimizations

    def add(self, energy, gain, change, distance, new):
        self.rows.append((energy, gain, change, distance, new))

    @property
    def ready(self):
        return len(self.rows) >= self.FEWEST

    def price(self, energy):
        """Expected evaluations of each optimization. Starts with a high energy take longer."""
        if not self.ready:
            return np.full(len(energy), 10.0)
        old, cost = np.array(self.costs[-self.MEMORY :], float).T
        low, high = np.percentile(old, [5, 95])
        middle, mean = np.clip(old, low, high).mean(), cost.mean()
        old = np.clip(old, low, high) - middle
        slope = (old * (cost - mean)).sum() / ((old**2).sum() + 5 * old.var() + 1.0)
        return np.clip(mean + slope * (np.clip(energy, low, high) - middle), mean / 2, 2 * mean)

    def change(self, energy, gain):
        """Expected energy changes, and the errors of the earlier ones.

        They come from a linear fit to the gain and the energy, as higher starts relax further than
        their first step suggests. Before there is enough experience, the gain itself is used.
        """
        if not self.ready:
            return gain, 3.0 * ndtri((np.arange(20) + 0.5) / 20)
        old_energy, old_gain, change = np.array(self.rows[-self.MEMORY :], float)[:, :3].T
        middle = np.median(old_energy)
        x = np.stack([np.ones(len(change)), old_energy - middle, old_gain], axis=1)
        guess = np.array([0.0, 0.0, 1.0])
        ridge = np.diag([1e-6, 1.0, 1.0])  # counts as much as one start 1 kcal/mol from the others
        weight = np.ones(len(change))
        for _ in range(8):  # outliers count less
            left = x.T * weight
            fit = np.linalg.solve(left @ x + ridge, left @ change + ridge @ guess)
            error = change - x @ fit
            weight = 1 / np.maximum(np.abs(error), 1.5 * np.median(np.abs(error)) + 1e-3)
            weight /= weight.max()
        return fit[0] + fit[1] * (energy - middle) + fit[2] * gain, np.sort(error)

    def chance(self, limit, energy, gain):
        """Chance that starts end below the energy limit.

        It is the share of earlier starts whose error was small enough. Many starts leave their
        basin and end several kcal/mol lower than expected, but hardly any end higher.
        """
        change, errors = self.change(energy, gain)
        share = (np.arange(len(errors)) + 0.5) / len(errors)
        return np.interp(limit - energy - change, errors, share, left=0.0, right=1.0)

    def new(self, distance):
        """Share of new minima among the earlier starts at the most similar distances."""
        if not self.ready:
            return np.ones(len(distance))
        known, new = np.array(self.rows[-self.MEMORY :], float)[:, 3:].T
        order = np.argsort(known, kind="stable")
        known, found = known[order], np.append(0.0, np.cumsum(new[order]))
        # The most similar ones are neighbours in this order. The window moves on as long as the
        # next one is closer than the first one.
        n = min(self.NEAR, len(known))
        first = np.searchsorted(known[:-n] + known[n:], 2 * distance)
        return (1 + found[first + n] - found[first]) / (1 + n)


class Waiting:
    """Starts with an xTB energy that wait for their optimization, and arrays to judge them all."""

    def __init__(self, size):
        self.starts, self.origin = [], np.zeros(0, "U16")
        self.energy, self.gain, self.distance = np.zeros((3, 0))
        self.angles, self.seen = np.zeros((0, size)), 0

    def __len__(self):
        return len(self.starts)

    def update(self, basins):
        """Bring the distances to the nearest known basin up to date."""
        self.distance = basins.distance(self.angles, self.distance, self.seen)
        self.seen = basins.count

    def add(self, starts, basins):
        if not starts:
            return
        self.update(basins)
        angles = np.array([s["angles"] for s in starts])
        self.starts += starts
        self.angles = np.concatenate([self.angles, angles])
        self.distance = np.append(self.distance, basins.distance(angles))
        for name in ("origin", "energy", "gain"):
            setattr(self, name, np.append(getattr(self, name), [s[name] for s in starts]))

    def remove(self, places):
        left = np.delete(np.arange(len(self)), places)
        self.starts = [self.starts[i] for i in left]
        for name in ("angles", "distance", "origin", "energy", "gain"):
            setattr(self, name, getattr(self, name)[left])


class Explorer:
    """`record(tag, meta, calculate)` may return the stored result of an earlier run."""

    def __init__(self, system, identity, seed, window, pool, record, operators=None):
        self.system, self.identity, self.window, self.pool = system, identity, window, pool
        self.record = record
        self.numberings = Numberings(system, identity)
        self.rng = np.random.default_rng([seed, 88])
        self.minima, self.classical = Archive(identity), Archive(identity)
        self.high = Archive(identity)  # ends of optimizations that were stopped far above the window
        self.relaxed = np.inf  # lowest strain so far
        size = len(system.even)
        self.queue = {FREE: Waiting(size), HELD: Waiting(size)}
        self._known = np.zeros((64, len(self.numberings.orders), len(system.q)))
        self.basins = Torus(size)  # fingerprints of the minima, for each equivalent numbering
        self.visited = {FREE: Torus(size), HELD: Torus(size)}  # proposals and what they gave
        self.aside = []  # force-field minima that resemble another structure, for a smaller reach
        self.learned = []  # torsions, energy, and for starts the gain and the forecast to apply
        self.model, self.fitted = None, 0
        self.tried = []  # torsions proposed by the pair model
        self.asked = 0  # amount of data when the pair operator was last used
        self.forecast = {FREE: Forecast(), HELD: Forecast()}
        self.promise = {}  # discoveries and evaluations to expect from each operator, fading
        self.trust = {}  # actual and expected discoveries from the starts of each operator, fading
        self.pulled = set()  # minima and the bonds that have been pulled to a metal in them
        self.reach = 1.0  # factor for SAME_BASIN and SAME_START
        self.evaluations = self.relaxations = self.batches = self.optimizations = 0
        self.lost = dict(invalid=0, repeated=0, failed=0, known=0)
        self.changed = {}  # minima with other bonds, stereochemistry or coordination, by kind
        self.input_problem = ""  # why the input itself has no minimum of this kind
        self.input_energy = None  # of its minimum
        self.history, self.seeded = [], {}
        flexible = system.ring_freedom + system.sphere_freedom
        flexible += len(system.invertible) + len(system.flips)
        usable = dict(OPERATORS)
        if not system.q:
            rigid = "explore", "embed", "ring", "pull"
            usable = {k: v for k, v in usable.items() if v[0] in rigid}
        if not flexible:
            usable.pop("embed", None)  # torsion moves already reach everything
        if not system.cranks:
            usable = {k: v for k, v in usable.items() if v[0] != "ring"}
        if not system.sphere_freedom:
            usable = {k: v for k, v in usable.items() if v[0] != "place"}
        if not Contacts(system).pairs:
            usable = {k: v for k, v in usable.items() if v[0] != "contact"}
        if not (system.reachable and system.new_bonds):
            usable.pop("pull", None)
        self.operators = {
            k: dict(proposals=0, found=0, cost=0.0)
            for k in usable
            if not operators or k in operators
        }
        path = Chem.GetDistanceMatrix(system.mol)  # bonds between the axes of any two torsions
        self.spacing = np.array(
            [[path[np.ix_(a[1:3], b[1:3])].min() for b in system.q] for a in system.q]
        )

    @property
    def cost(self):
        return self.evaluations + FORCE_FIELD_COST * self.relaxations

    @property
    def known(self):
        """Torsions of each class in minima, in all equivalent numberings."""
        return self._known[: len(self.minima.rows)]

    def low(self, window=None):
        return self.minima.low(self.window if window is None else window)

    def torsions(self, x):
        """Torsions of a structure in all equivalent numberings."""
        return self.numberings.fingerprints(x)[:, : len(self.system.q)]

    def learn(self, x, energy, gain=0.0, forecast=None):
        """Note the torsions and the energy of a structure. Returns the place of the new entries."""
        torsions, known = self.torsions(x), len(self.learned)
        self.learned += [(angles, energy, gain, forecast) for angles in torsions]
        if self.model:
            self.model.visit(torsions)
        return slice(known, len(self.learned))

    def correct(self, start, energy, x):
        """Replace the forecast for a start by the outcome of its optimization.

        If it has relaxed to other wells, its own wells hold no minimum. They keep the energy that
        the start had, which is high for a combination under strain.
        """
        n = len(self.system.q)
        turned = np.abs(wrap(self.system.angles(x) - start["angles"][:n]))
        if (turned > LEFT).any():
            energy = start["energy"]
        place = start["noted"]
        self.learned[place] = [(angles, energy, 0.0, None) for angles, *_ in self.learned[place]]

    def known_energies(self):
        """Torsions, in all numberings, and relaxed energies of all computed structures.

        For starts the energy after relaxation is a forecast, which improves during the search.
        """
        angles, energy, gain, applied = zip(*self.learned)
        energy, gain = np.array(energy), np.array(gain)
        for forecast in self.forecast.values():
            starts = np.array([f is forecast for f in applied])
            if starts.any():
                energy[starts] += forecast.change(energy[starts], gain[starts])[0]
        return np.array(angles), energy

    # Funnel ---------------------------------------------------------------------------------

    def screen(self, proposals, origin):
        """Clean up proposals. The new ones get an xTB energy and wait in the queue.

        Returns whether any proposal was valid.
        """
        self.relaxations += len(proposals)
        fresh, kind, invalid = [], proposals[0][2], self.lost["invalid"]
        settle = partial(_settle, limit=self.relaxed + STRAIN)
        for (how, start, _), result in zip(
            proposals, self.pool.map(settle, proposals, chunksize=4), strict=True
        ):
            if result is None:
                self.lost["invalid"] += 1
                if how in MOVED and kind is not FREE:
                    self.learn(start, np.inf)
                continue
            x, energy, strain = result
            x, self.relaxed = self.numberings.canonical(x), min(self.relaxed, strain)
            if energy is None or self.classical.add(energy, x)[1]:
                fresh.append(x)
            else:
                self.lost["repeated"] += 1
        if kind is not FREE or self.system.vague:
            new = self.sift(fresh, kind)
            self.lost["repeated"] += len(fresh) - len(new)
            fresh = new
        for x in fresh + [start for how, start, _ in proposals if how in MOVED]:
            self.visited[kind].add(self.numberings.fingerprints(x))
        starts = self.price(fresh, kind, origin)
        if self.forecast[kind].ready:
            cost = FORCE_FIELD_COST * len(proposals) + len(fresh)
            _, chance, price = self.prospects(kind, len(starts))
            self.offer(origin, cost, chance, price)
        return self.lost["invalid"] - invalid < len(proposals)

    def offer(self, origin, cost, chance=(), price=()):
        """Remember the discoveries and evaluations that a batch of proposals promises.

        The cost of the batch includes the clean-up and the first energy of all proposals. Of the
        starts, only those are optimized that raise the yield.
        """
        order = np.argsort(-np.divide(chance, price), kind="stable")
        found = np.append(0.0, np.cumsum(np.take(chance, order)))
        spent = np.append(0.0, np.cumsum(np.take(price, order))) + cost
        best = int(np.argmax(found / spent))
        self.rate(origin, found[best], spent[best])

    def rate(self, origin, found, spent):
        """Add the discoveries and evaluations of a batch to what its operator promises."""
        for name in self.promise:
            self.promise[name] = self.promise[name] * (KEEP if name == origin else STALE)
        for name in self.trust:
            self.trust[name] = self.trust[name] * STALE
        self.promise[origin] = self.promise.get(origin, np.zeros(2)) + (found, spent)

    def yields(self, names):
        """Expected discoveries and evaluations of operators.

        An operator without evidence is assumed to be average.
        """
        found, spent = np.transpose([self.promise[name] for name in names])
        return 1 + found, (spent.sum() + 200) / (found.sum() + 1) + spent

    def choose(self, names):
        """Draw the next operator, by its yield and the uncertainty of that."""
        found, spent = self.yields(names)
        return names[int(np.argmax(self.rng.gamma(found) / spent))]

    def alternative(self):
        """Discoveries per evaluation that new proposals of the best operator would bring."""
        if not self.promise:
            return 0.0
        found, spent = self.yields(list(self.promise))
        return float((found / spent).max())

    def untried(self, structures, kind, limit=None):
        """Indices of structures that resemble no earlier one, nor each other, in order."""
        if not len(self.system.even):
            return list(range(len(structures)))[:limit]
        if not structures:
            return []
        angles = np.array([self.system.fingerprint(x) for x in structures])
        near = self.visited[kind].near(angles, self.reach * SAME_START)
        near |= self.basins.near(angles, self.reach * SAME_BASIN)
        chosen, taken = [], np.zeros((0, angles.shape[1]))
        for i in np.flatnonzero(~near):
            if (np.abs(wrap(taken - angles[i])).max(1) < self.reach * SAME_START).any():
                continue
            chosen.append(int(i))
            taken = np.concatenate([taken, self.numberings.fingerprints(structures[i])])
            if len(chosen) == limit:
                break
        return chosen

    def sift(self, structures, kind):
        """Structures that resemble no earlier one.

        A force-field minimum is never new a second time. The others of these are therefore set aside.
        """
        new = self.untried(structures, kind)
        if kind is FREE:
            self.aside += [structures[i] for i in sorted({*range(len(structures))} - {*new})]
        return [structures[i] for i in new]

    def approach(self, budget):
        """Allow starts closer to known structures, such as the force-field minima set aside."""
        self.reach *= CLOSER
        former, self.aside = self.aside, []
        structures = self.sift(former, FREE)[: max(0, int(budget - self.cost))]
        if structures:
            for x in structures:
                self.visited[FREE].add(self.numberings.fingerprints(x))
            self.price(structures, FREE, "start")

    def price(self, structures, kind, origin):
        """Compute the xTB energy and gradient of new starts and put them in the queue."""
        structures = [np.asarray(x) for x in structures]
        rows = self.computed("energy", _energy, [x.tolist() for x in structures])
        self.evaluations += len(rows)
        self.spend(origin, len(rows))
        starts = [
            dict(
                row,
                x=x,
                gradient=np.array(row["gradient"]),
                angles=self.system.fingerprint(x),
                kind=kind,
                origin=origin,
            )
            for x, row in zip(structures, rows, strict=True)
            if row and "crash" not in row
        ]
        self.lost["failed"] += len(rows) - len(starts)
        for s in starts:
            s["noted"] = self.learn(s["x"], s["energy"], s["gain"], self.forecast[kind])
        self.queue[kind].add(starts, self.basins)
        return starts

    def prospects(self, kind, last=None):
        """Judge the waiting starts of one kind, or only the last ones.

        Returns the chance of each to give a new minimum in the window, the same corrected by the
        record of its operator, and the evaluations it will take.
        """
        waiting, forecast = self.queue[kind], self.forecast[kind]
        waiting.update(self.basins)
        part = slice(0 if last is None else len(waiting) - last, None)
        energy = waiting.energy[part]
        if not forecast.ready:
            # The first ones are drawn at random, since a forecast learned from the best looking
            # starts would be wrong for the rest.
            chance = np.zeros(len(energy))
            chance[self.rng.permutation(len(energy))[: forecast.FEWEST]] = 1.0
            return chance, chance, forecast.price(energy)
        chance = forecast.chance(self.minima.floor + self.window, energy, waiting.gain[part])
        new = forecast.new(waiting.distance[part])
        if self.system.vague:
            close = waiting.distance[part] < self.reach * SAME_BASIN
            new[close] = np.minimum(new[close], AGAIN)
        chance *= new
        # The starts of some operators do better or worse than others like them
        corrected = chance.copy()
        for origin, (found, said) in self.trust.items():
            corrected[waiting.origin[part] == origin] *= (10 + found) / (10 + said)
        return chance, np.minimum(corrected, 1.0), forecast.price(energy)

    def promising(self, limit):
        """Take the best waiting starts, if they promise more for their cost than new proposals.

        All others wait, because the yield of new proposals falls and the forecast improves.
        """
        best, goal = [], self.alternative()
        for kind, waiting in self.queue.items():
            if not len(waiting):
                continue
            plain, chance, price = self.prospects(kind)
            good = np.flatnonzero(chance >= np.clip(price * goal, LEAST, MOST))
            energy = waiting.energy[good] + waiting.gain[good]
            order = good[np.lexsort((energy, -chance[good] / price[good]))][:limit]
            for rank, i in enumerate(order):
                start = waiting.starts[i]
                start.update(chance=float(plain[i]), distance=float(waiting.distance[i]))
                best.append((-chance[i] / price[i], rank, kind, i, start))
        best = sorted(best, key=lambda b: b[:2])[:limit]
        for kind, waiting in self.queue.items():
            waiting.remove([i for *_, k, i, _ in best if k is kind])
        return [start for *_, start in best]

    def harvest(self, budget, once=False, size=32):
        """Optimize waiting starts until none is worth it. Returns the origins that found something."""
        successful = set()
        while self.cost < budget:
            starts = self.promising(size)
            if not starts:
                break
            successful |= self.optimize(starts)
            if once:
                break
        return successful

    def optimize(self, starts):
        """Optimize starts and return the origins of new low minima."""
        jobs = [(s["x"].tolist(), s["energy"], s["gradient"].tolist()) for s in starts]
        rows = self.computed("relax", self.watched(_relax), jobs)
        self.evaluations += sum(row["evaluations"] for row in rows)
        self.optimizations += len(rows)
        successful = set()
        judged = {kind: forecast.ready for kind, forecast in self.forecast.items()}
        for start, row in zip(starts, rows, strict=True):
            forecast, origin = self.forecast[start["kind"]], start["origin"]
            forecast.costs.append((start["energy"], row["evaluations"]))
            self.spend(origin, row["evaluations"])
            if judged[start["kind"]]:
                trust = 0.98 * self.trust.get(origin, np.zeros(2))
                self.trust[origin] = trust + (0.0, start["chance"])
            if self.system.vague:  # starts like this one end like it
                self.basins.add(self.numberings.fingerprints(start["x"]))
            end = self.judge(row, origin)
            if end is None:
                continue
            energy, x, new, low = end
            self.correct(start, energy, x)
            self.learn(x, energy)
            change = energy - start["energy"]
            forecast.add(start["energy"], start["gain"], change, start["distance"], new)
            if low:
                successful.add(origin)
                if judged[start["kind"]]:
                    self.trust[origin] += (1.0, 0.0)
        self.note()
        return successful

    def watched(self, optimize):
        """An optimization that ends early where this saves much. Minima up to the parent window are
        kept, as they can seed moves."""
        if not self.system.watched:
            return optimize
        ceiling = self.minima.floor + max(self.window, PARENT_WINDOW)
        return partial(optimize, watch=Watch(self.identity, ceiling, self.minima.rows))

    def judge(self, row, origin):
        """Note where an optimization has ended.

        Returns the energy, the geometry, whether it is a new place and whether it is a new low minimum,
        or None after a failure.
        """
        row = self.accepted(row)
        if "x" not in row or "issue" in row:
            reason = "new_bond" if row.get("stopped") == "new_bond" else "failed"
            self.lost[reason] = self.lost.get(reason, 0) + 1
            if "issue" in row and "stopped" not in row:
                self.note_change(row)
            return None
        energy, x = row["energy"], self.numberings.canonical(row["x"])
        if "stopped" in row:
            return energy, x, self.ended(row, energy, x), False
        new = self.keep(energy, x, origin)
        self.lost["known"] += not new
        low = new and energy <= self.minima.floor + self.window
        self.spend(origin, 0, found=int(low))
        return energy, x, new, low

    def pull(self, n):
        """Pull C-H bonds to the metals in low minima, each of them once.

        Minima with such an agostic bond are narrow, and their torsions can be those of a minimum
        without it. Moves of torsions therefore miss them. Returns the operator if it found something.
        """
        jobs = []
        for i in self.low().tolist():
            x = self.minima.rows[i]["x"]
            for atoms, length in self.system.agostic(x):
                if len(jobs) < n and (i, atoms) not in self.pulled:
                    self.pulled.add((i, atoms))
                    jobs.append((x.tolist(), atoms, length))
        rows = self.computed("pull", self.watched(_pull), jobs)
        spent = sum(row["evaluations"] for row in rows)
        self.evaluations += spent
        self.optimizations += len(rows)
        self.operators["pull"]["proposals"] += len(rows)
        self.spend("pull", spent)
        found = sum(end is not None and end[-1] for end in [self.judge(r, "pull") for r in rows])
        self.rate("pull", found, spent or n)
        self.note()
        return {"pull"} if found else set()

    def ended(self, row, energy, x):
        """Note an optimization that the watch has ended. Returns whether it led somewhere new."""
        self.lost[row["stopped"]] = self.lost.get(row["stopped"], 0) + 1
        if row["stopped"] == "known":
            self.minima.rows[row["like"]]["seen"] += 1
            return False
        new = self.high.add(energy, x)[1]
        if new:
            self.basins.add(self.numberings.fingerprints(x))
        return new

    def accepted(self, row):
        """The result of an optimization, without its issue if other names for equivalent atoms solve it."""
        x = self.identity.relabelled(row["x"]) if "issue" in row else None
        if x is None:
            return row
        return dict({k: v for k, v in row.items() if k != "issue"}, x=x.tolist())

    def note_change(self, row):
        """Count the minima that are another compound and remember the lowest one of each kind."""
        entry = self.changed.setdefault(row["issue"], dict(count=0, energy=np.inf))
        entry["count"] += 1
        if row["energy"] < entry["energy"]:
            entry.update(energy=row["energy"], x=row["x"])

    def keep(self, energy, x, origin):
        """Add a minimum and return whether it is new."""
        j, new = self.minima.add(energy, x, origin=origin, cost=self.cost)
        if j == len(self._known):
            self._known = np.concatenate([self._known, np.zeros_like(self._known)])
        if self.minima.rows[j]["x"] is x:  # new, or lower in energy and maybe numbered differently
            self._known[j] = self.torsions(x)
        if new:
            self.basins.add(self.numberings.fingerprints(x))
        return new

    def spend(self, origin, cost, found=0):
        """Book the cost and the discoveries of an operator."""
        if origin in self.operators:
            self.operators[origin]["cost"] += cost
            self.operators[origin]["found"] += found

    def computed(self, kind, function, jobs):
        """Run the xTB jobs of one batch, or read them back from an earlier run."""
        if not jobs:
            return []
        tag = f"explore-{self.batches:06}-{kind}"
        self.batches += 1
        meta = dict(input_sha256=backends.fingerprint(jobs))

        def run():
            rows = list(self.pool.map(function, jobs))
            crashes = [row["crash"] for row in rows if row and "crash" in row]
            if len(crashes) > max(1, len(rows) // 10):  # not stored, so a resumed run tries again
                raise RuntimeError(f"{len(crashes)} of {len(rows)} jobs failed. {crashes[0]}")
            return dict(rows=rows)

        return self.record(tag, meta, run)["rows"]

    def attempt(self, name):
        """Screen the next proposals of an operator. Returns whether any of them was valid."""
        proposals = self.propose(name)
        self.operators[name]["proposals"] += len(proposals)
        self.spend(name, FORCE_FIELD_COST * len(proposals))
        if proposals:
            return self.screen(proposals, name)
        self.offer(name, OPERATORS[name][2])
        return True

    # Proposal methods return (kind, start) ---------------------------------------------------

    def propose(self, name):
        """The next proposals of an operator, without those that resemble an earlier one."""
        method, drift, n = OPERATORS[name]
        make = getattr(self, method)
        if method in ("embed", "contact"):
            return [(*p, drift) for p in make(n)]
        ranked = method in ("kick", "segment")
        proposals = [p for _ in range(CANDIDATES if ranked else 1) for p in make(n)]
        moves = [x for kind, x in proposals if kind == "move"]
        if ranked:
            guess = self.surrogate().sampled(np.array([self.system.angles(x) for x in moves]))
            moves = [moves[i] for i in np.argsort(guess, kind="stable")]
        how = "copy" if self.system.adapts and method != "explore" else "move"
        out = [(how, moves[i], drift) for i in self.untried(moves, drift, n)]
        return out + [(*p, drift) for p in proposals if p[0] != "move"]

    def surrogate(self):
        """Pair model of all energies so far, fitted again when a tenth is new."""
        if self.model is None or len(self.learned) > 1.1 * self.fitted:
            angles, energy = self.known_energies()
            energy = np.where(np.isfinite(energy), energy, self.minima.floor + 10)
            self.model = PairModel(angles, energy, self.system.targets, self.rng)
            if self.tried:
                self.model.visit(self.tried)
            self.fitted = len(self.learned)
        return self.model

    def parents(self, n):
        """Low minima in random numberings, favouring low energies and those reached less often."""
        ids = self.low(PARENT_WINDOW)
        weight = np.exp(-(self.minima.energies[ids] - self.minima.floor) / 1.5)
        weight /= np.sqrt([self.minima.rows[i]["seen"] for i in ids])
        picks = self.rng.choice(len(ids), n, p=weight / weight.sum())
        which = self.rng.integers(len(self.numberings.orders), size=n)
        return [self.numberings.copy(self.minima.rows[ids[i]]["x"], k) for i, k in zip(picks, which)]

    def moved(self, base, delta):
        """Rotate torsions, and sometimes invert an amine, turn an amide or double bond or fold a ring."""
        rng, system = self.rng, self.system
        x = system.rotate(np.array(base), delta)
        if system.invertible and rng.random() < 0.3:
            x = system.invert(x, system.invertible[rng.integers(len(system.invertible))])
        if system.flips and rng.random() < 0.15:
            x = system.flip(x, system.flips[rng.integers(len(system.flips))])
        if system.folds and rng.random() < 0.3:
            x = system.crank(x, system.folds[rng.integers(len(system.folds))])
        return x

    def embed(self, n, loose=False):
        """Random structures, which the workers build from a seed.

        In loose ones, the ligands also take new places around metals that can rearrange. For such
        complexes this is what an odd seed means.
        """
        seeds = self.rng.integers(1, 2**31 - 1, n)
        if self.system.sphere_freedom:
            seeds = seeds // 2 * 2 + loose
        return [("embed", int(s)) for s in seeds]

    def place(self, n):
        """New places for the ligands around a metal, in a low minimum or in a random structure."""
        moves = n // 2 if self.system.ligands else 0
        out = [("move", self.system.rearranged(x, self.rng)) for x in self.parents(moves)]
        return out + self.embed(n - moves, loose=True)

    def contact(self, n):
        return [("contact", int(s)) for s in self.rng.integers(1, 2**31 - 1, n)]

    def kick(self, n):
        """Move one or two torsions of a low minimum to another well, or anywhere at times.

        The wells are the ideal ones and those in which minima have been found.
        """
        rng, out, wells = self.rng, [], self.surrogate().centres
        for base in self.parents(n):
            angles = self.system.angles(base)
            delta = rng.normal(0, 0.15, len(angles))
            count = min(len(angles), 1 + int(rng.random() < 0.5))
            for q in rng.choice(len(angles), count, replace=False):
                if rng.random() < 0.15:
                    delta[q] = rng.uniform(-np.pi, np.pi)
                else:
                    target = rng.choice(wells[q])
                    delta[q] = wrap(target + rng.normal(0, 0.35) - angles[q])
            out.append(("move", self.moved(base, delta)))
        return out

    def ring(self, n):
        """Turn one or two parts of a ring of a low minimum to the other side, or anywhere at times."""
        rng, cranks, out = self.rng, self.system.cranks, []
        for x in self.parents(n):
            for _ in range(1 + int(rng.random() < 0.5)):
                angle = rng.uniform(-np.pi, np.pi) if rng.random() < 0.3 else None
                x = self.system.crank(x, cranks[rng.integers(len(cranks))], angle, rng.normal(0, 0.2))
            out.append(("move", self.moved(x, rng.normal(0, 0.15, len(self.system.q)))))
        return out

    def segment(self, n):
        """Transplant neighbouring torsions from one low minimum to another.

        Half of the children also get one torsion in another well.
        """
        rng, out, wells = self.rng, [], self.surrogate().centres
        parents = self.parents(2 * n)
        for a, b in zip(parents[:n], parents[n:]):
            u, v = self.system.angles(a), self.system.angles(b)
            near = np.argsort(self.spacing[rng.integers(len(u))], kind="stable")
            take = near[: rng.integers(1, max(2, len(u)))]
            goal = u.copy()
            goal[take] = v[take]
            if rng.random() < 0.5:
                q = rng.integers(len(u))
                goal[q] = rng.choice(wells[q])
            delta = wrap(goal - u) + rng.normal(0, 0.12, len(u))
            out.append(("move", self.moved(a, delta)))
        return out

    def explore(self, n):
        """Force-field search from ideal torsions and from uniform or Boltzmann-weighted parents.

        Rings and the places of ligands around a metal are only sampled by embedding, which gets
        their share of the flexible coordinates.
        """
        rng, system, archive = self.rng, self.system, self.classical
        embedded = system.ring_freedom + system.sphere_freedom
        fraction = embedded / max(1, embedded + len(system.q))
        low = archive.low(3.0) if archive.rows else []
        out = []
        for _ in range(n):
            moves = system.q or system.flips or system.invertible
            if not len(low) or not moves or rng.random() < fraction:
                out += self.embed(1, loose=bool(system.sphere_freedom and rng.random() < 0.5))
                continue
            u = rng.random()
            if u < 0.2:
                base = np.array(archive.rows[0]["x"])
                goal = np.array([rng.choice(targets) for targets in system.targets])
                delta = wrap(goal - system.angles(base))
            else:
                weight = np.exp(-(archive.energies[low] - archive.floor) / 0.75)
                p = weight / weight.sum() if u >= 0.4 else None
                base = np.array(archive.rows[rng.choice(low, p=p)]["x"])
                delta = wrap(rng.normal(0, np.pi / 3, len(system.q)))
            out.append(("move", self.moved(base, delta)))
        return out

    def pair(self, n):
        """Well combinations with low energy under the pair model, reached from the nearest one.

        Each choice counts as a visit in all equivalent numberings. Those that relax into another
        combination leave no other trace and would otherwise be proposed again.
        """
        model = self.surrogate()
        ids = self.low(PARENT_WINDOW + 3)
        _, copies, torsions = self.known.shape
        states = model.state(self.known[ids].reshape(-1, torsions))
        out = []
        for _ in range(n):
            goal = model.choose()
            j = int((states != goal).sum(1).argmin())
            base = self.numberings.copy(self.minima.rows[ids[j // copies]]["x"], j % copies)
            now = self.system.angles(base)
            delta = np.where(states[j] != goal, wrap(model.centre(goal) - now), 0)
            delta += self.rng.normal(0, 0.08, len(delta))
            x = self.system.rotate(base, delta)
            torsions = self.torsions(x)
            self.tried += list(torsions)
            model.visit(torsions)
            out.append(("move", x))
        return out

    # Schedule -------------------------------------------------------------------------------

    def begin(self, row):
        """Note the minimum that the input leads to."""
        self.evaluations += row["evaluations"]
        self.optimizations += 1
        row = self.accepted(row)
        if "issue" in row and "stopped" not in row:
            self.note_change(row)
        if "issue" in row or "x" not in row:
            self.lost["failed"] += 1
            self.input_problem = row.get("stopped", row.get("issue", "not converged"))
            return
        self.input_energy = row["energy"]
        x = self.numberings.canonical(row["x"])
        self.learn(x, row["energy"])
        self.keep(row["energy"], x, "start")

    def prepare(self, attempts, size=64):
        """Start with a force-field search."""
        done = 0
        while done < attempts:
            n = min(size if done else 16, attempts - done)
            jobs = [(*p, FREE) for p in self.explore(n)]
            if not done and self.system.input_xyz is not None:
                jobs[0] = ("move", self.system.input_xyz, FREE)
            self.relaxations += n
            for r in self.pool.map(_settle, jobs, chunksize=4):
                if r is None:
                    self.lost["invalid"] += 1
                    continue
                x, energy, strain = r
                self.relaxed = min(self.relaxed, strain)
                if not self.classical.add(energy, self.numberings.canonical(x))[1]:
                    self.lost["repeated"] += 1
            done += n
        geometries = [r["x"] for r in self.classical.rows]
        if self.system.vague:
            geometries = self.sift(geometries, FREE)
        for x in geometries:
            self.visited[FREE].add(self.numberings.fingerprints(x))
        self.price(geometries, FREE, "start")
        self.seeded = dict(attempts=attempts, minima=len(geometries), cost=self.cost)

    def note(self):
        low = len(self.low()) if self.minima.rows else 0
        self.history.append(dict(cost=self.cost, optimizations=self.optimizations, low=low))

    def search(self, budget, quiet=4):
        """Spend the budget on the operators that promise the best yield.

        An operator rests after `quiet` batches in a row without a discovery and gets one more
        chance after each discovery of another operator. When all of them rest, they start again
        with proposals that may lie closer to known structures. If these are already as close as
        allowed, the search ends as soon as its second half has found nothing, for complexes its
        last three quarters, or when a batch has on average less than one new proposal. An operator
        that cannot build a single structure in a whole batch, such as contacts that the molecule
        cannot close, is not used again. The pair model also gets a batch whenever its data have
        grown by a quarter, because its earlier results say little about what it can do now.

        Until every operator has been tried, one batch of waiting starts is optimized at a time.
        The force-field start alone could otherwise use up a small budget, although other operators
        are usually more efficient.
        """
        silent, last, paused = dict.fromkeys(self.operators, 0), self.cost, 0.0
        self.harvest(budget, once=True)
        while not self.minima.rows and any(map(len, self.queue.values())) and self.cost < budget:
            self.harvest(budget, once=True)  # in case all of the first optimizations failed
        while self.minima.rows and self.cost < budget:
            live = [o for o in silent if silent[o] < quiet]
            if not live:
                if self.reach * CLOSER >= CLOSEST:
                    self.approach(budget)
                elif (
                    self.cost > self.system.persistence * last
                    or self.cost - paused < quiet * len(silent)
                ):
                    break
                silent, paused = dict.fromkeys(silent, 0), self.cost
                continue
            untried = [o for o in live if o not in self.promise]
            improved = "pair" in live and len(self.learned) > RETRY * self.asked
            name = untried[0] if untried else "pair" if improved else self.choose(live)
            if name == "pair":
                self.asked = len(self.learned)
            self.promise.setdefault(name, np.zeros(2))
            if name == "pull":
                usable, successful = True, self.pull(OPERATORS[name][2])
            else:
                usable, successful = self.attempt(name), set()
            successful |= self.harvest(budget, once=bool(untried))
            if successful:
                last = self.cost
                silent = {o: min(k, quiet - 1) for o, k in silent.items()}
            silent[name] = 0 if name in successful else silent[name] + 1
            if not usable:
                del silent[name]
        self.note()

    def late(self):
        """Share of the low minima found in the second half of the search, after the first starts.

        A large share means that a longer search would find more.
        """
        cost = np.array([self.minima.rows[i]["cost"] for i in self.low()])
        return float((cost > (self.seeded["cost"] + self.cost) / 2).mean())


def _input_minimum(system, info, timeout, record):
    """The input after an optimization, computed in its own process or read back."""
    x = np.asarray(system.input_xyz).tolist()

    def run():
        with started(1, system, info, timeout) as pool:
            row = pool.submit(_minimum, x).result()
        if "crash" in row:
            raise RuntimeError(f"The optimization of the input failed. {row['crash']}")
        return row

    meta = dict(input_sha256=backends.fingerprint(x))
    return record("explore-input", meta, run)


def _known_hessian(system, info, workers, timeout, x, record):
    """The Hessian of the method at a minimum (bohr), or None after a failure."""
    jobs = [(x.tolist(), atom) for atom in range(len(x))]

    def run():
        with started(workers, system, info, timeout) as pool:
            rows = list(pool.map(_slopes, jobs))
        crashes = [row["crash"] for row in rows if isinstance(row, dict)]
        if crashes:
            raise RuntimeError(f"The Hessian of the input failed. {crashes[0]}")
        return dict(rows=rows)

    rows = record("explore-hessian", dict(input_sha256=backends.fingerprint(jobs)), run)["rows"]
    if None in rows:
        return None
    hessian = np.concatenate(rows)
    return 0.5 * (hessian + hessian.T)


def explore(
    system,
    identity,
    info,
    *,
    seed,
    window,
    budget,
    workers,
    timeout,
    attempts=0,
    quiet=4,
    record=lambda tag, meta, calculate: calculate(),
    operators=None,
):
    """Run a complete search and return the Explorer."""
    first = known = None
    if system.adapts:
        first = _input_minimum(system, info, timeout, record)
        if "x" in first and "issue" not in first:  # otherwise the shape of the input has to do
            system, x = system.adapted(first["x"]), np.asarray(first["x"]) / BOHR
            if 2 * x.size <= WORTH * budget:
                hessian = _known_hessian(system, info, workers, timeout, x, record)
                known = None if hessian is None else (x, hessian)
                first = dict(first, evaluations=first["evaluations"] + 2 * x.size)
    with started(workers, system, info, timeout, known) as pool:
        state = Explorer(system, identity, seed, window, pool, record, operators)
        flexible = system.ring_freedom + system.sphere_freedom + len(system.q)
        # A quarter of the budget, but fewer starts if each of them may take more steps
        share = budget // 4 * Organic.settling // system.settling
        if first:
            state.begin(first)
        state.prepare(attempts or min(100 * max(1, flexible), max(16, share)))
        state.search(budget, quiet)
    return state
