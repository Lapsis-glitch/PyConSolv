"""M8: which learned generator finds most minima for the same number of GFN2 evaluations?

Every arm is a complete search with the funnel of the package and its unlearned moves: force-field
search, imposed contacts, kicks and transplanted segments. The first four arms differ in the
learned generator that competes with these moves for the budget:

none       no learned generator
shuffled   all GFN2 results so far, weighted by exp(-E/1.5), each torsion drawn independently
flow       periodic flow matching on the same data and weights
pair       Thompson sampling from the pair model, as in the package

shuffled is the control for flow, which has to learn more than the distribution of each torsion.
Both only use draws that resemble no known structure, so neither wastes proposals. Two more arms:

default    the search of the package: pair, and the same model selects one in four kicks and segments
ungated    as default, but every new start is optimized, without a forecast

usage: m8_generators.py run OUTPUT_DIR JOBS SEEDS NAME...
       m8_generators.py score OUTPUT_DIR
"""

import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from m8_panel import SMALL
from PyConSolv.ensemble import Options, backends, explore
from PyConSolv.ensemble.flow import fit_sample
from PyConSolv.ensemble.identity import Identity
from PyConSolv.ensemble.search import Organic, load_molecule
from PyConSolv.ensemble.surface import engine
from PyConSolv.sampling.molecule import wrap

BUDGET, DRAWS, HEAT, WINDOW = 40000, 4000, 1.5, 3.0
POINTS = (10000, 20000, 40000)
# Development molecules with 9 to 12 torsions. Smaller ones are exhausted within the budget.
MOLECULES = dict(
    ether=SMALL["ether"],
    chloride="CCCCCC(Cl)(CC)CCCCC",
    amide="CCCNP(=S)(NCCC)NCCC",
    phosphate="CCCCOP(=O)(CCCC)OCCCC",
    thiol="COC(=O)CCCCCCCCCCS",
)
ARMS = ("none", "shuffled", "flow", "pair", "default", "ungated")


class Drawn(explore.Explorer):
    """The search with draws from a density of all results so far in place of the pair model."""

    def __init__(self, *args):
        super().__init__(*args)
        self.draws, self.seen = None, 0

    def pair(self, n):
        if self.draws is None or len(self.learned) > 1.1 * self.seen:
            self.draws, self.seen = self.density(), len(self.learned)
        moves = []
        for start in range(0, len(self.draws), 4 * n):
            moves += [self.built(goal) for goal in self.draws[start : start + 4 * n]]
            moves = [moves[i] for i in self.untried(moves, explore.HELD, n)]
            if len(moves) == n:
                break
        return [("move", x) for x in moves]

    def built(self, goal):
        """Structure with these torsions, made from the most similar low minimum."""
        ids = self.low(explore.PARENT_WINDOW + 3)
        apart = np.abs(wrap(self.known[ids] - goal)).sum(2)
        i, k = np.unravel_index(apart.argmin(), apart.shape)
        base = self.numberings.copy(self.minima.rows[ids[i]]["x"], k)
        return self.system.rotate(base, wrap(goal - self.system.angles(base)))

    def data(self):
        """Torsions and weights of every computed structure, in all equivalent numberings."""
        angles, energy = self.known_energies()
        angles, energy = angles[np.isfinite(energy)], energy[np.isfinite(energy)]
        weight = np.exp(-np.minimum(energy - energy.min(), 12) / HEAT)
        return angles, weight / weight.sum()


class Flow(Drawn):
    def density(self):
        angles, weight = self.data()
        return fit_sample(angles, DRAWS, int(self.rng.integers(2**31)), weights=weight)


class Shuffled(Drawn):
    def density(self):
        angles, weight = self.data()
        rows = self.rng.choice(len(angles), (DRAWS, angles.shape[1]), p=weight)
        draws = angles[rows, np.arange(angles.shape[1])]
        return wrap(draws + self.rng.normal(0, 0.15, draws.shape))


def run(job):
    path, name, seed, arm = job
    if path.exists():
        return path.stem, "exists"
    explore.Explorer = dict(flow=Flow, shuffled=Shuffled).get(arm, Explorer)
    explore.CANDIDATES = CANDIDATES if arm in ("default", "ungated") else 1
    operators = [o for o in explore.OPERATORS if arm != "none" or o != "pair"]
    explore.LEAST, explore.MOST = (0.0, 0.0) if arm == "ungated" else (LEAST, MOST)
    options = Options(smiles=MOLECULES[name], refine="gfn2", solvent="water")
    mol = load_molecule(options)
    system, identity = Organic(mol), Identity(mol, merge_mirrors=True)
    info = dict(backends.describe("gfn2", options, system.elements), engine=engine("gfn2"))
    clock = time.process_time()
    state = explore.explore(
        system,
        identity,
        info,
        seed=seed,
        window=WINDOW,
        budget=BUDGET,
        workers=1,
        timeout=300,
        operators=operators,
    )
    result = dict(
        name=name,
        seed=seed,
        arm=arm,
        cost=state.cost,
        optimizations=state.optimizations,
        own_seconds=time.process_time() - clock,
        operators=state.operators,
        rows=[dict(energy=r["energy"], cost=r["cost"]) for r in state.minima.rows],
    )
    path.write_text(json.dumps(result))
    return path.stem, f"{len(state.low())} low minima, {state.optimizations} optimizations"


# The values of the package, kept because one process runs several arms
Explorer, CANDIDATES = explore.Explorer, explore.CANDIDATES
LEAST, MOST = explore.LEAST, explore.MOST


def score(folder):
    """Minima within WINDOW of the best energy of any run, after the same cost."""
    runs = defaultdict(list)
    for path in sorted(folder.glob("*.json")):
        d = json.loads(path.read_text())
        runs[d["name"]].append(d)
    table = {}
    for name, group in runs.items():
        floor = min(r["energy"] for d in group for r in d["rows"])
        for d in group:
            cost = np.array([r["cost"] for r in d["rows"] if r["energy"] <= floor + WINDOW])
            table[name, d["arm"], d["seed"]] = [(cost <= c).sum() for c in POINTS]
    names, seeds = list(runs), sorted({s for *_, s in table})
    print("low minima after " + ", ".join(map(str, POINTS)) + " evaluations, mean over seeds")
    print(" " * 10 + "".join(f"{n:>20s}" for n in names) + "   relative to none (range over seeds)")
    for arm in ARMS:
        cells, relative = "", []
        for name in names:
            values = np.array([table[name, arm, s] for s in seeds])
            cells += f"{'/'.join(f'{v:.0f}' for v in values.mean(0)):>20s}"
            relative.append(np.log(values / [table[name, "none", s] for s in seeds]))
        by_seed = np.exp(np.mean(relative, axis=0))
        text = "  ".join(
            f"{np.exp(np.mean(relative, axis=(0, 1))[k]):.2f} ({by_seed[:, k].min():.2f}-{by_seed[:, k].max():.2f})"
            for k in range(len(POINTS))
        )
        print(f"{arm:10s}{cells}   {text}")


if __name__ == "__main__":
    folder = Path(sys.argv[2])
    if sys.argv[1] == "score":
        score(folder)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        seeds, names = [int(s) for s in sys.argv[4].split(",")], sys.argv[5:] or list(MOLECULES)
        jobs = [
            (folder / f"{n}-{s}-{a}.json", n, s, a) for s in seeds for n in reversed(names) for a in ARMS
        ]
        with ProcessPoolExecutor(int(sys.argv[3])) as pool:
            for label, status in pool.map(run, jobs):
                print(label, status, flush=True)
