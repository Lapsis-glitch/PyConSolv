"""M8: does flow matching add anything to the pair model if both compete in the same search?

Two more arms for the comparison of m8_generators.py, with the same molecules, seeds and budget:

both     the search of the package, with draws from the flow as one more kind of proposal
ranked   as both, but the pair model selects the best quarter of the draws

usage: m8_both.py run OUTPUT_DIR JOBS SEEDS NAME...
       m8_both.py score OUTPUT_DIR GENERATORS_DIR
"""

import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import m8_generators as m8
from PyConSolv.ensemble import Options, backends, explore
from PyConSolv.ensemble.identity import Identity
from PyConSolv.ensemble.search import Organic, load_molecule
from PyConSolv.ensemble.surface import engine


class Both(m8.Flow):
    pair = m8.Explorer.pair  # the pair model of the package
    flow = m8.Drawn.pair  # draws of the flow that resemble no known structure


class Ranked(Both):
    def flow(self, n):
        moves = [x for _, x in m8.Drawn.pair(self, 4 * n)]
        if not moves:
            return []
        guess = self.surrogate().sampled(np.array([self.system.angles(x) for x in moves]))
        return [("move", moves[i]) for i in np.argsort(guess, kind="stable")[:n]]


ARMS = dict(both=Both, ranked=Ranked)


def with_flow(operators):
    """The proposals of the package, with the flow after the pair model."""
    result = {}
    for name, entry in operators.items():
        result[name] = entry
        if name == "pair":
            result["flow"] = ("flow", explore.HELD, 32)
    return result


OPERATORS = with_flow(explore.OPERATORS)


def run(job):
    path, name, seed, arm = job
    if path.exists():
        return path.stem, "exists"
    explore.Explorer, explore.OPERATORS = ARMS[arm], OPERATORS
    options = Options(smiles=m8.MOLECULES[name], refine="gfn2", solvent="water")
    mol = load_molecule(options)
    system, identity = Organic(mol), Identity(mol, merge_mirrors=True)
    info = dict(backends.describe("gfn2", options, system.elements), engine=engine("gfn2"))
    clock = time.process_time()
    state = explore.explore(
        system,
        identity,
        info,
        seed=seed,
        window=m8.WINDOW,
        budget=m8.BUDGET,
        workers=1,
        timeout=300,
        operators=list(OPERATORS),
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


def score(folder, reference):
    """Minima within WINDOW of the best energy of any run, as in m8_generators.py."""
    runs = defaultdict(list)
    for path in sorted(reference.glob("*.json")) + sorted(folder.glob("*.json")):
        d = json.loads(path.read_text())
        runs[d["name"]].append(d)
    table, operators = {}, defaultdict(lambda: defaultdict(lambda: np.zeros(2)))
    for name, group in runs.items():
        floor = min(r["energy"] for d in group for r in d["rows"])
        for d in group:
            cost = np.array([r["cost"] for r in d["rows"] if r["energy"] <= floor + m8.WINDOW])
            table[name, d["arm"], d["seed"]] = [(cost <= c).sum() for c in m8.POINTS]
            for origin, o in d["operators"].items():
                operators[d["arm"]][origin] += o["found"], o["cost"]
    names, seeds = list(runs), sorted({s for _, arm, s in table if arm in ARMS})
    for base in ("none", "default"):
        print(f"low minima relative to {base} after {m8.POINTS} evaluations (range over seeds)")
        for arm in ("pair", "default", *ARMS):
            ratio = [
                [np.divide(table[n, arm, s], table[n, base, s]) for s in seeds] for n in names
            ]
            by_seed = np.exp(np.log(ratio).mean(0))
            mean = np.exp(np.log(ratio).mean((0, 1)))
            cells = zip(mean, by_seed.min(0), by_seed.max(0))
            print(f"{arm:10s}" + "  ".join(f"{m:.2f} ({a:.2f}-{b:.2f})" for m, a, b in cells))
    print("new low minima per 1000 evaluations and share of the evaluations")
    for arm in ARMS:
        total = sum(cost for _, cost in operators[arm].values())
        for origin in ("pair", "flow"):
            found, cost = operators[arm][origin]
            print(f"{arm:10s}{origin:6s}{1000 * found / cost:6.1f}{cost / total:7.1%}")


if __name__ == "__main__":
    folder = Path(sys.argv[2])
    if sys.argv[1] == "score":
        score(folder, Path(sys.argv[3]))
    else:
        folder.mkdir(parents=True, exist_ok=True)
        seeds, names = [int(s) for s in sys.argv[4].split(",")], sys.argv[5:] or list(m8.MOLECULES)
        jobs = [
            (folder / f"{n}-{s}-{a}.json", n, s, a)
            for s in seeds
            for n in reversed(names)
            for a in ARMS
        ]
        with ProcessPoolExecutor(int(sys.argv[3])) as pool:
            for label, status in pool.map(run, jobs):
                print(label, status, flush=True)
