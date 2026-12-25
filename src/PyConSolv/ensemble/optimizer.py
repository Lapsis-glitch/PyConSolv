"""Geometry optimization in redundant internal coordinates.

Bond lengths, angles and torsions of a flexible molecule are nearly independent of each other. A
quasi-Newton optimizer therefore needs far fewer gradients in these coordinates than in Cartesian
ones. Everything here is in atomic units.
"""

from itertools import combinations

import numpy as np
from rdkit import Chem
from scipy.linalg import cho_factor, cho_solve, eigh

# Starting force constants: bonds, angles, torsions (total per bond), straight bends, positions.
STRETCH, BEND, TWIST, STRAIGHT, POSITION = 0.45, 0.16, 0.021, 0.1, 0.05
SPAN = 0.05  # distances between the neighbours of a metal, and volumes between their directions
TOO_WIDE = -0.985  # cosine of 170 degrees, where torsions become useless
OPPOSITE = -0.906  # neighbours of a metal at a larger angle than this cosine define no torsion
SOFTEST = 1e-3  # lowest curvature assumed for a step
SOFTEST_START = 2e-3  # and for a starting Hessian taken from elsewhere, about that of a torsion
CLOSE = 0.01  # accuracy of the geometry after a step, relative to the step


class Internal:
    """Bonds, angles and torsions of a connected molecule, with their derivatives.

    hubs are atoms whose neighbours can lie opposite each other, such as metals. The distances
    between these neighbours take the place of the angles. If the neighbours lie in a plane, only the
    signed volumes between three of their directions tell how they move out of it. Torsions need two
    neighbours that are far from opposite in the reference structure. straight adds atoms to those
    with a linear hybridization, and contacts are further pairs of atoms whose distance matters.
    """

    def __init__(self, mol, hubs=(), reference=None, straight=(), contacts=()):
        near, straight = _neighbours(mol), _straight(mol) | set(straight)
        self.atoms, self.mol, self.hubs, self.straight = len(near), mol, hubs, straight
        self.contacts = [(int(i), int(j)) for i, j in contacts]
        bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
        spans = [
            (i, k)
            for j in hubs
            if j not in straight
            for n, i in enumerate(near[j])
            for k in near[j][n + 1 :]
        ] + self.contacts
        spans = list(dict.fromkeys(spans))  # two metals can share two donors
        angles = [
            (i, j, k)
            for j, around in enumerate(near)
            if j not in straight and j not in hubs
            for n, i in enumerate(around)
            for k in around[n + 1 :]
        ]
        # Each axis comes with its next atoms on the inside, which cannot define a torsion.
        axes = [(j, k, k, j) for j, k in bonds if j not in straight and k not in straight]
        self.bends = []  # previous atom, straight atom, next atom, end of the chain, side atom
        for chain in straight_chains(mol, straight):
            first, last = chain[0], chain[-1]
            axes.append((first, last, chain[1], chain[-2]))  # around the whole straight part
            side = [(first, a) for a in near[first] if a != chain[1]]
            side += [(last, a) for a in near[last] if a != chain[-2]]
            if hubs:  # a neighbour of a metal can continue the line
                inside = {first: chain[1], last: chain[-2]}
                side.sort(key=lambda s: abs(_cosine(reference, inside[s[0]], *s)))
            if side:
                self.bends += [(*c, *side[0]) for c in zip(chain, chain[1:], chain[2:])]
        torsions, twist = [], []
        for j, k, after, before in axes:
            left, right = set(near[j]) - {after}, set(near[k]) - {before}
            new = [(i, j, k, m) for i in left for m in right if len({i, j, k, m}) == 4]
            if j in hubs:
                new = [t for t in new if _cosine(reference, *t[:3]) > OPPOSITE]
            if k in hubs:
                new = [t for t in new if _cosine(reference, *t[1:]) > OPPOSITE]
            torsions += new
            twist += [TWIST / len(new) for _ in new]
        self.bonds = np.array(bonds + spans, dtype=int).reshape(-1, 2)
        self.angles = np.array(angles, dtype=int).reshape(-1, 3)
        self.torsions = np.array(torsions, dtype=int).reshape(-1, 4)
        corners = [(j, *three) for j in hubs for three in combinations(near[j], 3)]
        self.corners = np.array(corners, dtype=int).reshape(-1, 4)
        self.constants = np.r_[
            np.full(len(bonds), STRETCH),
            np.full(len(spans), SPAN),
            np.full(len(angles), BEND),
            twist,
            np.full(2 * len(self.bends), STRAIGHT),
            np.full(len(corners), SPAN),
        ]
        n = len(self.bonds) + len(angles)
        self.turns = slice(n, n + len(torsions))
        # Without torsions nothing moves an atom out of a plane, for example in formaldehyde.
        self.whole = not torsions
        if self.whole:
            self.constants = np.r_[self.constants, np.full(3 * self.atoms, POSITION)]

    def __call__(self, x):
        """Values and derivatives of all coordinates."""
        return self.values(x), self.derivatives(x)

    def names(self):
        """The atoms and the kind of each coordinate, to find it again in other sets."""
        kinds = "bonds", "angles", "torsions"
        plain = [(kind, *row) for kind in kinds for row in getattr(self, kind).tolist()]
        bends = [("bends", *bend, side) for bend in self.bends for side in (0, 1)]
        whole = [("position", k) for k in range(3 * self.atoms)] if self.whole else []
        return plain + bends + [("corners", *row) for row in self.corners.tolist()] + whole

    def renewed(self, x):
        """Coordinates that suit x better, or None.

        Ligands of a metal can become linear or move to opposite sides during an optimization.
        Torsions with such an angle are undefined.
        """
        if not self.hubs or not len(self.torsions):
            return None
        i, j, k, m = self.torsions.T
        opened = set()
        for a, b, c in ((i, j, k), (m, k, j)):
            cosine = (_unit(x[a] - x[b])[0] * _unit(x[c] - x[b])[0]).sum(1)
            opened.update(b[cosine < TOO_WIDE].tolist())
        if not opened:
            return None
        near = _neighbours(self.mol)
        straight = {b for b in opened if len(near[b]) == 2}
        return Internal(self.mol, self.hubs, x, self.straight | straight, self.contacts)

    def values(self, x):
        """Lengths, angles, torsions and the deviations of straight parts."""
        i, j = self.bonds.T
        lengths = _unit(x[i] - x[j])[1]
        i, j, k = self.angles.T
        cosine = (_unit(x[i] - x[j])[0] * _unit(x[k] - x[j])[0]).sum(1)
        i, j, k, m = self.torsions.T
        axis = x[k] - x[j]
        p, q = _cross(x[j] - x[i], axis), _cross(axis, x[m] - x[k])
        turn = np.arctan2((_cross(p, q) * _unit(axis)[0]).sum(1), (p * q).sum(1))
        parts = [lengths, np.arccos(np.clip(cosine, -1, 1)), turn]
        parts += [_straight_bend(x[list(bend)]) for bend in self.bends]
        parts.append(self._volumes(x)[0])
        return np.concatenate([*parts, x.ravel()] if self.whole else parts)

    def _volumes(self, x):
        """Volumes between three directions at a hub, and their derivatives for the three atoms."""
        hub, *ends = self.corners.T
        (u, a), (v, b), (w, c) = (_unit(x[i] - x[hub]) for i in ends)
        faces = _cross(v, w), _cross(w, u), _cross(u, v)
        volume = (u * faces[0]).sum(1)[:, None]
        slopes = [(f - volume * d) / r[:, None] for f, d, r in zip(faces, (u, v, w), (a, b, c))]
        return volume[:, 0], slopes

    def derivatives(self, x):
        """One row per coordinate, one column per Cartesian component."""
        out, start = np.zeros((len(self.constants), self.atoms, 3)), 0

        def add(atoms, *parts):
            nonlocal start
            rows = np.arange(start, start + len(atoms))
            for column, part in zip(atoms.T, parts, strict=True):
                out[rows, column] += part
            start += len(atoms)

        i, j = self.bonds.T
        u, _ = _unit(x[i] - x[j])
        add(self.bonds, u, -u)
        i, j, k = self.angles.T
        (u, a), (v, b) = _unit(x[i] - x[j]), _unit(x[k] - x[j])
        cosine = np.clip((u * v).sum(1), -1, 1)
        sine = np.sqrt(np.maximum(1 - cosine**2, 1e-12))
        di = (cosine[:, None] * u - v) / (a * sine)[:, None]
        dk = (cosine[:, None] * v - u) / (b * sine)[:, None]
        add(self.angles, di, -di - dk, dk)
        i, j, k, m = self.torsions.T
        first, axis, last = x[j] - x[i], x[k] - x[j], x[m] - x[k]
        p, q, length = _cross(first, axis), _cross(axis, last), _unit(axis)[1]
        di = -(length / np.maximum((p * p).sum(1), 1e-9))[:, None] * p
        dm = (length / np.maximum((q * q).sum(1), 1e-9))[:, None] * q
        s = ((first * axis).sum(1) / length**2)[:, None]
        t = ((last * axis).sum(1) / length**2)[:, None]
        add(self.torsions, di, -(1 + s) * di + t * dm, s * di - (1 + t) * dm, dm)
        h = 1e-4
        shifts = h * np.eye(15).reshape(15, 5, 3)
        for bend in self.bends:
            y = x[list(bend)]
            slope = (_straight_bend(y + shifts) - _straight_bend(y - shifts)) / (2 * h)
            for column, atom in enumerate(bend):  # an atom can have two roles
                out[start : start + 2, atom] += slope.reshape(2, 5, 3)[:, column]
            start += 2
        slopes = self._volumes(x)[1]
        add(self.corners, -sum(slopes), *slopes)
        out = out.reshape(len(out), 3 * self.atoms)
        if self.whole:
            out[start:] = np.eye(x.size)
        return out

    def difference(self, a, b):
        """a - b, with the shorter way around for torsions."""
        d = a - b
        d[self.turns] = (d[self.turns] + np.pi) % (2 * np.pi) - np.pi
        return d


def _rigid(x):
    """Unit vectors for the overall translations and three rotations."""
    n, (a, b, c) = len(x), (x - x.mean(0)).T
    rows = np.zeros((6, n, 3))
    rows[[0, 1, 2], :, [0, 1, 2]] = 1 / np.sqrt(n)
    rows[3, :, 1], rows[3, :, 2] = c, -b
    rows[4, :, 0], rows[4, :, 2] = -c, a
    rows[5, :, 0], rows[5, :, 1] = b, -a
    rows[3:] /= np.sqrt(a @ a + b @ b + c @ c)
    return rows.reshape(6, -1)


def _unit(v):
    length = np.sqrt((v * v).sum(1))
    return v / length[:, None], length


def _cross(a, b):
    """np.cross for rows of three numbers, without its overhead."""
    (a, b, c), (d, e, f) = a.T, b.T
    return np.stack([b * f - c * e, c * d - a * f, a * e - b * d], axis=1)


def _cosine(x, i, j, k):
    """Cosine of the angle at j."""
    (u, v), _ = _unit(np.array([x[i] - x[j], x[k] - x[j]]))
    return u @ v


def _neighbours(mol):
    return [[n.GetIdx() for n in a.GetNeighbors()] for a in mol.GetAtoms()]


def _straight(mol):
    """Atoms with two neighbours on opposite sides."""
    return {
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetHybridization() == Chem.HybridizationType.SP and a.GetDegree() == 2
    }


def straight_chains(mol, straight=None):
    """Maximal chains of such atoms, each with the atoms at both ends."""
    near, straight = _neighbours(mol), _straight(mol) if straight is None else straight
    chains, seen = [], set()
    for start in sorted(straight):
        if start in seen:
            continue
        chain = [start]
        for _ in range(2):  # extend one side, then the other
            chain.reverse()
            while chain[-1] in straight:
                seen.add(chain[-1])
                following = [n for n in near[chain[-1]] if n not in chain]
                if not following:
                    break
                chain.append(following[0])
        chains.append(chain)
    return chains


def _straight_bend(x):
    """Deviation of three atoms from a line in two directions, fixed by a side atom."""
    before, centre, after, end, side = np.moveaxis(x, -2, 0)
    axis = after - before
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    across = side - end
    across = across - (across * axis).sum(-1, keepdims=True) * axis
    across = across / np.linalg.norm(across, axis=-1, keepdims=True)
    u, v = before - centre, after - centre
    both = u / np.linalg.norm(u, axis=-1, keepdims=True)
    both = both + v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.stack([(both * across).sum(-1), (both * np.cross(axis, across)).sum(-1)])


class Model:
    """Quadratic model of the energy around one geometry."""

    def __init__(self, internal, x, energy, gradient):
        self.internal, self.x, self.energy, self.gradient = internal, x, energy, gradient.ravel()
        self.q, self.b = internal(x)
        rigid = _rigid(x)
        # Without the overall motions the metric would not be invertible.
        self.overall = rigid.T @ rigid + 1e-10 * np.eye(x.size)
        self.metric = self.b.T @ self.b + self.overall
        self.factor = cho_factor(self.metric)
        self.force = self.b @ cho_solve(self.factor, self.gradient)

    def step(self, hessian, trust):
        """Newton step within the trust radius. Returns it, the predicted energy change and its size.

        The size is measured in internal coordinates.
        """
        curvature = self.b.T @ hessian @ self.b
        try:
            s = -cho_solve(cho_factor(curvature + self.overall), self.gradient)
            size = np.sqrt(s @ self.metric @ s)
            if size <= trust:
                return self.b @ s, 0.5 * self.gradient @ s, size
        except np.linalg.LinAlgError:
            pass
        # Modes with unit length in internal coordinates
        curvature, modes = eigh(curvature, self.metric)
        stiffness = np.maximum(np.abs(curvature), SOFTEST)
        slope, shift = modes.T @ self.gradient, 0.0
        for _ in range(50):
            s = -slope / (stiffness + shift)
            size = np.linalg.norm(s)
            if size <= trust * 1.001 and (not shift or size > trust * 0.999):
                break
            shift += (size / trust - 1) * size**2 / (s**2 / (stiffness + shift)).sum()
            shift = max(shift, 0.0)
        return self.b @ (modes @ s), slope @ s + 0.5 * (curvature * s**2).sum(), size

    def moved(self, step):
        """Geometry whose internal coordinates come closest to the present ones plus a step."""
        x, difference, first, smallest = self.x, step, None, np.inf
        for _ in range(50):  # with constant derivatives, which is cheap and good enough
            shift = cho_solve(self.factor, self.b.T @ difference)
            size = np.abs(shift).max()
            first = first or size
            if size > 2 * smallest:  # the targets contradict each other; keep the last geometry
                break
            smallest = min(size, smallest)
            x = x + (shift * min(1.0, 0.5 / max(size, 1e-9))).reshape(-1, 3)
            if size < max(CLOSE * first, 1e-6):
                break
            difference = self.internal.difference(self.q + step, self.internal.values(x))
        return x


def starting_hessian(internal, x, cartesian):
    """Express an approximate Cartesian Hessian, such as that of a force field, in internal ones.

    The coordinates are redundant. Combinations that no motion of the atoms can produce at this
    geometry keep the simple starting constants.
    """
    b, rigid = internal.derivatives(x), _rigid(x)
    curvature, modes = eigh(cartesian, b.T @ b + rigid.T @ rigid + 1e-10 * np.eye(x.size))
    moves = b @ modes
    inside = np.linalg.norm(moves, axis=0) > 0.5  # not the overall translations and rotations
    moves, curvature = moves[:, inside], np.maximum(np.abs(curvature[inside]), SOFTEST_START)
    rest = np.eye(len(b)) - moves @ moves.T
    return (moves * curvature) @ moves.T + (rest * internal.constants) @ rest


class Transfer:
    """The Hessian of one minimum as a starting Hessian for other conformers.

    In internal coordinates, the constants of bonds, angles and torsions are nearly the same
    everywhere. What differs are the contacts between atoms. contacts(x) returns their share of the
    Cartesian Hessian.
    """

    def __init__(self, internal, x, cartesian, contacts):
        self.contacts = contacts
        self.place = {name: k for k, name in enumerate(internal.names())}
        self.hessian = starting_hessian(internal, x, cartesian - contacts(x))

    def __call__(self, internal, x):
        place = np.array([self.place.get(name, -1) for name in internal.names()])
        shared = np.flatnonzero(place >= 0)
        hessian = np.diag(internal.constants)
        hessian[np.ix_(shared, shared)] = self.hessian[np.ix_(place[shared], place[shared])]
        b = internal.derivatives(x)
        return starting_hessian(internal, x, b.T @ hessian @ b + self.contacts(x))


def first_gain(internal, x, energy, gradient, hessian=None, trust=1.0):
    """Energy change that the starting model predicts for the first step.

    It forecasts how much energy a structure will lose in its optimization.
    """
    hessian = np.diag(internal.constants) if hessian is None else hessian
    return Model(internal, x, energy, gradient).step(hessian, trust)[1]


def minimize(
    internal,
    surface,
    x,
    first=None,
    hessian=None,
    *,
    gradient=5e-4,
    energy=1e-6,
    limit=100,
    stop=None,
):
    """Minimize an energy surface. Returns geometry, energy and whether it converged.

    `surface(x)` returns energy and gradient, and `first` are those of the first geometry if they
    are known. `hessian` is an optional starting Hessian in internal coordinates. The convergence
    limits lie between the levels "tight" and "vtight" of xTB. On flexible molecules 95% of the
    energies end within 0.015 kcal/mol of the minimum.

    `stop(x, energy, change, target)` can end the minimization before every step. It also gets the
    energy change that the next step promises and the geometry to which it leads. Any true answer is
    returned instead of the convergence.
    """
    hessian = np.diag(internal.constants) if hessian is None else hessian
    here = Model(internal, x, *(first or surface(x)))
    here, _, answer = _descend(surface, here, hessian, 1.0, gradient, energy, limit, stop)
    return here.x, here.energy, answer


def pulled(internal, surface, x, hessian, *, atoms, length, force=0.1, limit=100, stop=None):
    """Minimum next to the place where a spring has pulled two atoms together, like `minimize`.

    The spring goes as soon as the energy hardly changes, or after 25 steps. A minimum that owes its
    existence to such a contact is narrow. The Hessian with the curvature found so far and short
    steps keep the minimizer from jumping out of it. All values are in atomic units.
    """

    def spring(x):
        bond, slope = x[atoms[0]] - x[atoms[1]], np.zeros_like(x)
        distance = np.linalg.norm(bond)
        slope[atoms[0]] = force * (1 - length / distance) * bond
        slope[atoms[1]] = -slope[atoms[0]]
        return 0.5 * force * (distance - length) ** 2, slope

    def held(x):
        (energy, slope), (more, pull) = surface(x), spring(x)
        return energy + more, slope + pull

    here = Model(internal, x, *held(x))
    here, hessian, _ = _descend(held, here, hessian, 0.5, 5e-3, 1e-4, 25, None)
    more, pull = spring(here.x)
    here = Model(here.internal, here.x, here.energy - more, here.gradient.reshape(-1, 3) - pull)
    here, _, answer = _descend(surface, here, hessian, 0.1, 5e-4, 1e-6, limit, stop)
    return here.x, here.energy, answer


def _descend(surface, here, hessian, trust, gradient, energy, limit, stop):
    """Follow the energy down from a model. Returns the last model, the Hessian and the answer."""
    for _ in range(limit - 1):
        step, predicted, size = here.step(hessian, trust)
        y = here.moved(step)
        answer = stop and stop(here.x, here.energy, predicted, y)
        if answer:
            return here, hessian, answer
        there = Model(here.internal, y, *surface(y))
        # Damped BFGS update, which keeps the Hessian positive
        d, change = here.internal.difference(there.q, here.q), there.force - here.force
        hd = hessian @ d
        dhd, dc = d @ hd, d @ change
        if dhd > 1e-14:
            weight = 1.0 if dc >= 0.2 * dhd else 0.8 * dhd / (dhd - dc)
            change = weight * change + (1 - weight) * hd
            hessian = hessian - np.outer(hd, hd) / dhd + np.outer(change, change) / (d @ change)
        rise = there.energy - here.energy
        quality = rise / predicted if predicted < 0 else 1.0
        if rise > 1e-6 or quality < 0.25:
            trust = max(0.02, 0.4 * size)
        elif quality > 0.7 and size > 0.8 * trust:
            trust = min(2.0, 2 * trust)
        if rise < 1e-4:  # otherwise try a shorter step from the same place
            here = there
            if abs(rise) < energy and np.linalg.norm(here.gradient) < gradient:
                return here, hessian, True
            other = here.internal.renewed(here.x)
            if other is not None:
                hessian = starting_hessian(other, here.x, here.b.T @ hessian @ here.b)
                here = Model(other, here.x, here.energy, here.gradient.reshape(-1, 3))
    return here, hessian, False
