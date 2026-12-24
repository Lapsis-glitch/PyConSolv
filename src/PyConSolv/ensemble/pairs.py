"""Energy model over torsional wells, used to choose combinations worth computing.

Each torsion is reduced to the wells in which minima have been found, plus its ideal ones. The
energy of a combination is a sum of single and pair terms with Gaussian priors. The posterior is
exact and cheap, so Thompson sampling can balance low predicted energies against little-known terms.
Angles are in radians, energies in kcal/mol.
"""

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse import csr_matrix

from PyConSolv.sampling.molecule import wrap

CEILING = 10.0  # energies above the lowest one are clipped here, kcal/mol
SINGLE, PAIR, NOISE = 1.5, 0.8, 0.6  # prior standard deviations and residual, kcal/mol


def wells(angles, targets):
    """Peaks of a smoothed histogram of one torsion, plus the target angles far from any peak."""
    grid = np.radians(np.arange(-180, 180, 5))
    count, _ = np.histogram(wrap(angles), np.radians(np.arange(-180, 181, 1)))
    fine = np.radians(np.arange(-180, 180, 1) + 0.5)
    # A width of 13 degrees separates the alkane wells near 65 and 100 degrees
    density = np.exp(20 * (np.cos(grid[:, None] - fine[None]) - 1)) @ count
    peak = (density >= np.roll(density, 1)) & (density > np.roll(density, -1))
    centres = list(grid[peak & (density > 0.03 * density.max())])
    for t in targets:
        if all(abs(wrap(t - c)) > np.radians(40) for c in centres):
            centres.append(t)
    return np.array(centres)


class PairModel:
    """Fit torsions and energies. `targets` holds the ideal angles of each torsion.

    Equivalent numberings and mirror images of a structure have to be given explicitly.
    """

    def __init__(self, angles, energies, targets, rng, data=20000, pool=40000, listed=600000):
        a, y = np.asarray(angles, float), np.asarray(energies, float)
        self.rng = rng
        self.centres = [wells(*column) for column in zip(a.T, targets, strict=True)]
        self.size = np.array([len(c) for c in self.centres])
        n = 1 + self.size.sum()
        self.single = np.cumsum(np.r_[1, self.size[:-1]])
        self.pair = []
        for i in range(len(self.size)):
            for j in range(i + 1, len(self.size)):
                self.pair.append((i, j, n))
                n += self.size[i] * self.size[j]
        self.prior = np.full(n, PAIR**-2)
        self.prior[1 : 1 + self.size.sum()] = SINGLE**-2
        self.prior[0] = 0.02

        y = np.minimum(y - y.min(), CEILING)
        states = self.state(a)
        if len(states) > data:  # keep all low energies and a random part of the others
            order = np.argsort(y, kind="stable")
            chosen = np.r_[order[: data // 2], rng.choice(order[data // 2 :], data // 2, False)]
            states, y = states[chosen], y[chosen]
        terms = self._terms(states)
        rows = np.arange(0, terms.size + 1, terms.shape[1])
        x = csr_matrix((np.ones(terms.size), terms.ravel(), rows), shape=(len(states), n))
        gram = (x.T @ x).toarray() / NOISE**2 + np.diag(self.prior)
        self.factor = cholesky(gram, lower=True)
        half = solve_triangular(self.factor, x.T @ y / NOISE**2, lower=True)
        self.mean = solve_triangular(self.factor, half, lower=True, trans=1)
        # Choices are made among the combinations that look best now, visited ones last.
        self.pool = self._combinations(states[np.argsort(y, kind="stable")[:5000]], listed)
        self.codes, first = np.unique(self._code(self.pool), return_index=True)
        self.pool, self.visits = self.pool[first], np.zeros(len(first))
        self.visit(a)
        parts = np.array_split(self.pool, 1 + len(self.pool) // 20000)
        energy = np.concatenate([self.mean[self._terms(part)].sum(1) for part in parts])
        best = np.sort(np.argsort(energy + self.visits, kind="stable")[:pool])
        self.pool, self.codes, self.visits = self.pool[best], self.codes[best], self.visits[best]
        self.terms = self._terms(self.pool)

    def _combinations(self, low, limit):
        """All combinations, or if there are too many, low ones with one to three other wells."""
        if np.prod(self.size.astype(float)) <= limit:
            return np.indices(self.size).reshape(len(self.size), -1).T
        pool, wells = low[self.rng.integers(len(low), size=limit)], self.rng.integers(1, 4, limit)
        for k in range(3):
            row = np.flatnonzero(wells > k)
            q = self.rng.integers(len(self.size), size=len(row))
            pool[row, q] = self.rng.integers(0, self.size[q])
        return pool

    def _terms(self, states):
        columns = [np.zeros(len(states), int)]
        columns += [o + states[:, i] for i, o in enumerate(self.single)]
        columns += [o + states[:, i] * self.size[j] + states[:, j] for i, j, o in self.pair]
        return np.stack(columns, axis=1)

    def state(self, angles):
        """Index of the nearest well for each torsion."""
        a = np.atleast_2d(angles)
        nearest = [np.abs(wrap(a[:, [i]] - c)).argmin(1) for i, c in enumerate(self.centres)]
        return np.stack(nearest, axis=1)

    def centre(self, state):
        return np.array([c[k] for c, k in zip(self.centres, state)])

    def _code(self, states):
        """One integer per combination."""
        code = np.zeros(len(states), np.int64)
        for column, size in zip(states.T, self.size):
            code = code * int(size) + column
        return code

    def draw(self):
        """One set of parameters from the posterior."""
        noise = self.rng.standard_normal(len(self.mean))
        return self.mean + solve_triangular(self.factor, noise, lower=True, trans=1)

    def sampled(self, angles):
        """Energies under one draw of the parameters, so that unknown regions get their chance."""
        return self.draw()[self._terms(self.state(angles))].sum(1)

    def visit(self, angles):
        """Count more structures, whose combinations then get chosen less often."""
        code = self._code(self.state(angles))
        place = np.minimum(np.searchsorted(self.codes, code), len(self.codes) - 1)
        np.add.at(self.visits, place[self.codes[place] == code], 1)

    def choose(self, cost=1.0):
        """A combination by Thompson sampling. Each earlier visit costs `cost` kcal/mol."""
        return self.pool[int((self.draw()[self.terms].sum(1) + cost * self.visits).argmin())]
