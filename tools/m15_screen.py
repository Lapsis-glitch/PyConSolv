"""Nonadaptive, one-step oracle screen. Never promote a child to parent."""
from m15_reference import ROOT, WORKERS, VacuumDiol, minimize, pack, save, write_npz
from diol_amplitude import wrapped_moment
from PyConSolv.sampling.molecule import wrap
from scipy.optimize import brentq
from scipy.special import ndtr
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter as clock
import hashlib
import json
import numpy as np
import pandas as pd

SEEDS = list(range(9300,9320))
ARMS = ['oracle','restart','fixed']
SIGMA = brentq(lambda z:wrapped_moment(z)-(np.pi/3)**2,.8,5.)
BUDGETS = [5000,20000,40000]


def select(n, refs):
    if n==4:
        return list(range(len(refs)))
    # Stratify the grid sample across energy and overlap, and include each rare
    # shifted-only class. One representative per merged class.
    table = pd.DataFrame(refs).drop_duplicates('merged')
    chosen = [0]+table[table.merged_sources=='shifted'].proper.tolist()
    remaining = table[~table.proper.isin(chosen)].sort_values(['delta','proper'])
    rng = np.random.default_rng(9218)
    for indices in np.array_split(remaining.index, 30-len(chosen)):
        group = remaining.loc[indices]
        source = rng.choice(sorted(group.merged_sources.unique()))
        chosen.append(int(rng.choice(group[group.merged_sources==source].proper)))
    return chosen


def measure(s, x):
    m = s.at(x)
    f = s.field(m)
    y = x.ravel().tolist()
    def pair():
        f.CalcEnergy(y)
        f.CalcGrad(y)
    def bench(fn):
        t = clock()
        for _ in range(300):
            fn()
        return (clock()-t)/300
    measurements = []
    for _ in range(7):
        measurements.append([bench(pair),bench(lambda:f.CalcEnergy(y)),bench(lambda:s.check(x))])
    pair_s,e_s,check_s = np.median(measurements,axis=0)
    return dict(pair_s=pair_s,energy_s=e_s,check_s=check_s,
                energy_equiv=e_s/pair_s,check_equiv=check_s/pair_s)


def run_batch(job):
    n,seed,arm,offset,parents,coords = job
    dest = ROOT/'screen'/f'c{n}-{seed}-{arm}-{offset:04d}.npz'
    if dest.exists():
        return
    s = VacuumDiol(n)
    out, moves, timing = [],[],[]
    for i,p in enumerate(parents,offset):
        x = coords[p]
        t = clock()
        rng = np.random.default_rng([n,seed,i])
        z = rng.normal(size=len(s.q))
        if arm=='restart':
            inc = wrap(2*np.pi*ndtr(z)-np.pi-s.angles(x))
        else:
            inc = wrap(SIGMA*z)
        y = s.rotate(x,inc)
        start = clock()
        r = minimize(s,y)
        timing.append([start-t,clock()-start])
        moves.append(inc)
        out.append(r)
    write_npz(dest,**pack(out),parent=parents,moves=moves,timing=timing)


def run():
    (ROOT/'screen').mkdir(exist_ok=True)
    jobs = []
    config = dict(seeds=SEEDS,arms=ARMS,sigma=SIGMA,attempts_per_parent=200,
                  budgets=BUDGETS,primary='20000 counted gradient calls per block, merged 3 kcal/mol, 0.25 A',
                  decision='screen 1.10 yield ratio vs restart, inspect fixed and parent heterogeneity; no adaptive policy claim',
                  rng='normal([n,seed,attempt]), restart via normal CDF; random permuted cycles of parent panel',
                  files={})
    for f in [Path(__file__),Path('tools/m15_reference.py'),Path('tools/m15_freeze.py'),
              Path('tools/diol_amplitude.py'),*sorted(Path('src/PyConSolv/sampling').glob('*.py'))]:
        config['files'][str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    for n in (4,8):
        path = ROOT/f'c{n}_frozen.json'
        refs = json.loads(path.read_text())['refs']
        panel = select(n,refs)
        coords = {p:np.array(refs[p]['x']) for p in panel}
        config[f'c{n}'] = dict(panel=panel,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        calibration = ROOT/f'c{n}_calibration.json'
        if not calibration.exists():
            save(calibration,measure(VacuumDiol(n),coords[0]))
        for seed in SEEDS:
            rng = np.random.default_rng([seed,n,1])
            cycle = np.concatenate([rng.permutation(panel) for _ in range(10)])
            for arm in ARMS:
                parents = cycle if arm=='oracle' else np.zeros_like(cycle)
                for i in range(0,len(parents),50):
                    jobs.append((n,seed,arm,i,parents[i:i+50],coords))
    path = ROOT/'screen.json'
    if path.exists() and json.loads(path.read_text())!=config:
        raise ValueError('incompatible screen')
    save(path,config)
    np.random.default_rng(9200).shuffle(jobs)
    t = clock()
    with ProcessPoolExecutor(WORKERS) as pool:
        for i,_ in enumerate(pool.map(run_batch,jobs)):
            if i%100==0:print(i,len(jobs),round(clock()-t,1),flush=True)
    print('done',clock()-t)


if __name__=='__main__':
    run()
