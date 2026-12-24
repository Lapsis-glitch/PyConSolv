"""Conformers behind the frames of a simulation.

The solvent model of a simulation and the implicit one of the search are different energy surfaces.
Their torsion wells do not coincide, and conformers that are common in solution may lie above the
energy window of the search. Here, frames are optimized with the method of the search. The minima
that they reach can be compared with its conformers, counted, and added to them.
"""

from concurrent.futures import ProcessPoolExecutor
import copy

import numpy as np

from PyConSolv.ensemble import explore
from PyConSolv.ensemble.identity import DistanceIndex

BATCH, MOST = 2000, 10000  # frames optimized at once and at most
MISSING = 0.05  # population that the result may lack before more frames are optimized


def heavy_rule(identity, heavy):
    """The same identity rule for the heavy atoms alone.

    O-H, N-H and S-H bonds point to the solvent, which the search does not see.
    """
    keep = np.asarray(identity._keep)
    place = np.flatnonzero(np.asarray(heavy)[keep])
    new = np.full(len(keep), -1)
    new[place] = np.arange(len(place))
    rule = copy.copy(identity)
    rule._keep = keep[place].tolist()
    rule._proper, rule._improper = (
        np.unique(new[maps[:, place]], axis=0) if len(maps) else maps[:, place]
        for maps in (identity._proper, identity._improper)
    )
    rule._maps = np.unique(np.concatenate([rule._proper, rule._improper]), axis=0)
    rule.exchanges = [new[pairs[np.isin(pairs, place).all(axis=1)]] for pairs in identity.exchanges]
    rule._xh = identity._xh[:0]
    pyramids = new[identity._pyramids]
    rule._pyramids = pyramids[(pyramids >= 0).all(axis=1)]
    return rule


def averages(share, groups):
    """Mean and error of populations from blocks, and the means of the groups.

    share has a row for each block, those of the first group first. The error comes from the blocks
    or from the groups, whichever is larger, because slow changes show only between the groups.
    """
    error = share.std(axis=0, ddof=1) / np.sqrt(len(share))
    by_group = share.reshape(groups, -1, share.shape[1]).mean(axis=1)
    if groups > 1:
        error = np.maximum(error, by_group.std(axis=0, ddof=1) / np.sqrt(groups))
    return share.mean(axis=0), error, by_group


def sample(x, count, discard=0.2, blocks=5):
    """Frames at regular times from all copies in turn, as (groups * blocks, frames, atoms, 3)."""
    groups, frames, copies, atoms, _ = x.shape
    first = int(discard * frames)
    length = (frames - first) // blocks
    x = x[:, first : first + length * blocks].reshape(groups * blocks, length, copies, atoms, 3)
    i = np.arange(min(length * copies, int(np.ceil(count / len(x)))))
    return x[:, i * length // len(i), i % copies]


def _minimum_of_frame(x):
    """Minimum that a frame leads to, after relaxing bonds and angles, which vibrate in a simulation."""
    y = explore._worker["system"].tidy(x)
    return explore._minimum(x if y is None else y)


def _accepted(end, identity):
    """The end of an optimization, only with its evaluations if this is another compound or no minimum.

    Equivalent atoms can change places in a simulation, and mirror images look like another isomer. If
    other names for the atoms solve this, the result has these.
    """
    if "issue" in end and identity is not None:
        x = identity.relabelled(end["x"])
        if x is not None:
            return dict(energy=end["energy"], x=x.tolist(), evaluations=end["evaluations"])
    good = "x" in end and "issue" not in end
    return end if good else dict(evaluations=end["evaluations"])


def minima(system, geometries, info, workers, timeout, frames=True, identity=None):
    """Energy (kcal/mol) and geometry x of the minimum that each geometry leads to.

    Also the number of evaluations. Without energy and x, the optimization failed.
    """
    if frames and identity is not None:  # the restraints of tidy() refer to the input
        geometries = [identity.oriented(x) for x in geometries]
    with ProcessPoolExecutor(
        workers, initializer=explore._start, initargs=(system, info, timeout)
    ) as pool:
        work = _minimum_of_frame if frames else explore._minimum
        return [_accepted(end, identity) for end in pool.map(work, geometries, chunksize=4)]


class Conformers:
    """Conformers to look up geometries with the same arrangement of the heavy atoms."""

    def __init__(self, rule):
        self.rule, self.index, self.energy, self.x = rule, DistanceIndex(rule), [], []

    def add(self, energy, x):
        self.energy.append(energy)
        self.x.append(np.asarray(x))
        self.index.add(x)
        return len(self.x) - 1

    def like(self, x):
        """Numbers of all conformers with the arrangement x."""
        near = self.index.candidates(x, len(self.x))
        return [int(k) for k in near if self.rule.equivalent(self.x[k], x)]


class Census:
    """Conformers that frames lead to, compared with those of a search.

    label has the number of the conformer for each frame, or -1 if its optimization failed. lowest
    has the energy and geometry of the lowest minimum of each conformer, and known the numbers that
    the same conformer has in the search.
    """

    def __init__(self, search):
        self.search, self.found = search, Conformers(search.rule)
        self.label, self.lowest, self.known, self.evaluations = [], [], [], 0

    def add(self, ends):
        """Assign the minima of more frames, starting from the lowest."""
        label = [-1] * len(ends)
        good = [i for i, end in enumerate(ends) if "x" in end]
        for i in sorted(good, key=lambda i: ends[i]["energy"]):
            energy, x = ends[i]["energy"], np.asarray(ends[i]["x"])
            same = self.found.like(x)
            if not same:
                same = [self.found.add(energy, x)]
                self.lowest.append((energy, x))
                self.known.append(self.search.like(x))
            elif energy < self.lowest[same[0]][0]:
                self.lowest[same[0]] = energy, x
            label[i] = same[0]
        self.label += label
        self.evaluations += sum(end["evaluations"] for end in ends)

    def missing(self):
        """Estimated population of the conformers that neither the search nor a frame has shown.

        This is the share of frames that are the only one with a conformer unknown to the search
        (Good and Turing). It is a little too low if successive frames resemble each other.
        """
        label = np.array(self.label)
        count = np.bincount(label[label >= 0], minlength=len(self.known))
        single = sum(n == 1 and not known for n, known in zip(count, self.known))
        return float(single / max(1, count.sum()))


def survey(system, search, x, method, discard=0.2, blocks=5, most=None):
    """Optimize batches of frames until few conformers are missing.

    Returns the census and the block of each frame. Those of the first group come first.
    """
    most = MOST if most is None else most
    frames, step = sample(x, most, discard, blocks), max(1, most // BATCH)
    census, block = Census(search), []
    for k in range(min(step, frames.shape[1])):
        part = frames[:, k::step]
        census.add(minima(system, part.reshape(-1, *part.shape[2:]), **method))
        block += np.repeat(np.arange(len(part)), part.shape[1]).tolist()
        if not census.lowest:
            raise RuntimeError("No frame of the simulation could be optimized")
        if census.missing() <= MISSING:
            break
    return census, np.array(block)


def quench(system, identity, x, conformers, method, *, temperature=298.15, blocks=5):
    """Count the conformers that the frames x of a simulation lead to.

    x has the shape (groups, frames, copies, atoms, 3). method holds the arguments info, workers and
    timeout of minima(), and most for the largest number of frames. conformers are minima of this
    method, dicts with id, energy (kcal/mol) and x. Geometries with the same arrangement of the heavy
    atoms are one conformer here. The lowest one of the search represents it or, if the search had
    none, the lowest minimum of a frame.
    """
    search = Conformers(heavy_rule(identity, system.heavy))
    for c in conformers:
        search.add(c["energy"], c["x"])
    energy, size = np.array(search.energy), len(conformers)
    copies = np.array([identity.degeneracy(y) for y in search.x])
    weight = copies * np.exp(-(energy - energy.min()) / (0.0019872 * temperature))
    weight /= weight.sum()

    method = dict(method, identity=identity)
    most = method.pop("most", None)
    census, block = survey(system, search, x, method, blocks=blocks, most=most)
    # The number of the lowest one in the search, or a larger number for a new conformer
    key = [
        min(same, key=search.energy.__getitem__) if same else size + k
        for k, same in enumerate(census.known)
    ]
    keys, place = np.unique(key, return_inverse=True)
    members = [set() for _ in keys]
    for k, same in zip(place, census.known):
        members[k].update(same)
    label = np.array(census.label)
    good = label >= 0
    number = np.zeros((len(x) * blocks, len(keys)))
    np.add.at(number, (block[good], place[label[good]]), 1)
    share = number / np.maximum(1, number.sum(axis=1, keepdims=True))
    population, error, by_group = averages(share, len(x))

    floor, rows = min(energy.min(), *(e for e, _ in census.lowest)), []
    for i in np.argsort(-population, kind="stable"):
        k, known = keys[i], sorted(members[i])
        low, y = (energy[k], search.x[k]) if known else census.lowest[k - size]
        rows.append(
            dict(
                id=conformers[k]["id"] if known else f"explicit-{len(rows) + 1:06}",
                population=float(population[i]),
                error=float(error[i]),
                groups=by_group[:, i].tolist(),
                relative_kcal_mol=float(low - floor),
                conformers=[conformers[j]["id"] for j in known],
                implicit_weight=float(weight[known].sum()),
                x=y.tolist(),
            )
        )
    unseen = sorted(set(range(size)).difference(*members))
    return dict(
        conformers=rows,
        frames=len(label),
        failed=int((~good).sum()),
        evaluations=census.evaluations,
        covered=float(sum(r["population"] for r in rows if r["conformers"])),
        missing=census.missing(),
        unseen=[conformers[j]["id"] for j in unseen],
        unseen_weight=float(weight[unseen].sum()),
    )
