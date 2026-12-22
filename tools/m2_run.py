"""Frozen confirmatory C8 runs. No access to reference classes in run_one."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'

import hashlib
import json
import platform
import sys
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter as clock
import numpy as np
import scipy
from scipy.special import ndtr
from rdkit import rdBase

from PyConSolv.sampling.molecule import TARGETS, embed, wrap
from m15_reference import VacuumDiol, base, write_npz, save
from m15_freeze import Index
from m15_screen import SIGMA
from m2_optimizer import relax

ROOT = Path('runs/m2')
REF = Path('runs/m15/c8_frozen.json')
ARMS = ('fixed','restart','portfolio','archive')
STARTS = ('trans','embed1','embed2','embed3','strained')
MASTER = 261221307
SEEDS = list(range(20))
LIMIT = 1_000_000
WORKERS = 24
CHECK = 1.1994496031600403
ENERGY = .3597820940964156
MAX_TRIALS = 12000


def inputs():
    s = VacuumDiol(8)
    starts = {}
    for name,seed in zip(STARTS[:4], [None,10801,10802,10803]):
        x = base(s) if seed is None else embed(s.mol,seed)
        r = relax(s,x)
        if r.reason:
            raise ValueError(name)
        starts[name] = dict(x=r.x.tolist(),energy=r.energy,embedding_seed=seed)
    last = json.loads(REF.read_text())['refs'][-1]
    starts['strained'] = dict(x=last['x'],energy=last['energy'],source=last['proper'])
    return starts


def freeze():
    ROOT.mkdir(exist_ok=True,parents=True)
    if (ROOT/'lock.json').exists():
        raise FileExistsError('already frozen')
    save(ROOT/'starts.json',inputs())
    files = [*sorted(Path('tools').glob('m2_*.py')),Path('tools/m15_reference.py'),
             Path('tools/m15_freeze.py'),Path('tools/m15_screen.py'),Path('tools/diol_amplitude.py'),
             Path('tools/diol.py'),Path('tools/benchmark_sampling.py'),Path('tools/analyze_sampling.py'),
             *sorted(Path('src/PyConSolv/sampling').glob('*.py')),REF, ROOT/'starts.json',
             ROOT/'protocol.md',Path('runs/m15/c8_calibration.json')]
    config = dict(base=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  master=MASTER,starts=STARTS,seeds=SEEDS,arms=ARMS,workers=WORKERS,threads=1,
                  python=sys.version,os=platform.platform(),rdkit=rdBase.rdkitVersion,
                  scipy=scipy.__version__,numpy=np.__version__,limit=LIMIT,
                  cpu=next(a for a in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in a),
                  sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    save(ROOT/'lock.json',config)
    print(hashlib.sha256((ROOT/'lock.json').read_bytes()).hexdigest())


def verify():
    config = json.loads((ROOT/'lock.json').read_text())
    for p,digest in config['sha256'].items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=digest:
            raise ValueError('protocol mismatch '+p)


class Archive:
    """Reference-free online classes and local-launch statistics."""
    def __init__(self,s,start):
        self.index = Index(s.path,MAX_TRIALS+1,mirror=True)
        self.x = []
        self.e = np.full(MAX_TRIALS+1,np.inf)
        self.reward = np.zeros_like(self.e)
        self.spent = np.zeros_like(self.e)
        self.best = np.inf
        self.admit(start)

    def admit(self,r):
        i = self.index.find(r.x)
        fresh = i<0
        if fresh:
            i = self.index.add(r.x)
            self.x.append(r.x)
        if r.energy < self.e[i]:
            self.x[i] = r.x
            self.index.xyz[i] = r.x[self.index.path]
            from scipy.spatial.distance import pdist
            self.index.features[i] = pdist(self.index.xyz[i])
            self.e[i] = r.energy
            self.best = min(self.best,r.energy)
        return i, fresh and r.energy<=self.best+3

    def choose(self, u, v):
        if u<.2:
            return -1
        ids = np.flatnonzero(self.e[:len(self.x)]<=self.best+3)
        if u<.4:
            return int(ids[int(v*len(ids))])
        rate = (self.reward[ids]+2.5)/(self.spent[ids]+2500.)
        weight = np.exp(-(self.e[ids]-self.best)/.75)*rate
        cdf = np.cumsum(weight)
        return int(ids[min(len(ids)-1,np.searchsorted(cdf, v*cdf[-1]))])

    def update(self,p,novel,cost):
        if p>=0:
            self.reward[p] = .9*self.reward[p]+int(novel)
            self.spent[p] = .9*self.spent[p]+cost


def charge(r):
    return r.gradients + (r.energies-r.gradients)*ENERGY + CHECK*(1+int(not r.reason))


def run_one(job):
    start,seed,arm,x = job
    dest = ROOT/'trials'/f'{start}-{seed:02d}-{arm}.npz'
    if dest.exists():
        return
    t0 = clock()
    s = VacuumDiol(8)
    initial = relax(s,x)
    if initial.reason:
        raise ValueError('start')
    archive = Archive(s,initial)
    fixed = initial.x
    angles = s.angles(fixed)
    rng = np.random.default_rng([MASTER,STARTS.index(start),seed])
    spent = charge(initial)
    rows = []
    setup = clock()-t0
    while spent<LIMIT:
        if len(rows)>=MAX_TRIALS:
            raise RuntimeError('attempt ceiling')
        begin = clock()
        u,v = rng.random(2)
        z = rng.normal(size=9)
        if arm=='archive':
            p = archive.choose(u,v)
        else:
            p = -1 if arm=='restart' or (arm=='portfolio' and u<.5) else 0
        selected = clock()
        if p<0:
            parent = fixed
            parent_energy = initial.energy
            inc = wrap(TARGETS[np.minimum(2,(3*ndtr(z)).astype(int))]-angles)
        else:
            parent = archive.x[p] if arm=='archive' else fixed
            parent_energy = archive.e[p] if arm=='archive' else initial.energy
            inc = wrap(SIGMA*z)
        y = s.rotate(parent,inc)
        proposed = clock()
        r = relax(s,y)
        relaxed = clock()
        cost = charge(r)
        spent += cost
        gid,novel = (-1,False) if r.reason else archive.admit(r)
        if arm=='archive':
            archive.update(p,novel,cost)
        end = clock()
        rows.append((spent,p,parent_energy,gid,novel,r.reason,r.energy,r.initial,r.gradients,
                     r.energies,r.residual,r.iterations,selected-begin,proposed-selected,
                     relaxed-proposed,end-relaxed,end-t0,y,r.x))
    keys = ('cost','parent','parent_energy','gid','novel','reason','energy','initial','gradients',
            'energies','residual','iterations','selection_s','proposal_s','relax_s','identity_s',
            'elapsed','y','x')
    data = {k:np.asarray([np.nan if v is None else v for v in column])
            for k,column in zip(keys,zip(*rows))}
    write_npz(dest,**data,setup=setup,start_gradients=initial.gradients,start_cost=charge(initial))


def jobs():
    starts = json.loads((ROOT/'starts.json').read_text())
    result = [(p,i,a,np.array(starts[p]['x'])) for p in STARTS for i in SEEDS for a in ARMS]
    np.random.default_rng(MASTER).shuffle(result)
    return result


def launch():
    verify()
    (ROOT/'trials').mkdir(exist_ok=True)
    t = clock()
    with ProcessPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(run_one,j) for j in jobs()]
        for i,future in enumerate(as_completed(futures),1):
            future.result()
            if i%10==0:
                print(i,'of',len(futures),'complete',round(clock()-t,1),'s',flush=True)


if __name__=='__main__':
    {'freeze':freeze,'run':launch}[sys.argv[1]]()
