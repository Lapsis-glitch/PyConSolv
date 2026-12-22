"""Generate and validate the source-stratified M1.5 reference before any screen."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'

import hashlib
import json
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import scipy
from rdkit import rdBase

from PyConSolv.sampling.counted import VacuumDiol, minimize
from PyConSolv.sampling.molecule import TARGETS, distances, embed, label
from benchmark_sampling import save

ROOT = Path('runs/m15')
WORKERS = 12
BATCH = 128
MD = dict(dt=.5, temperature=600., friction=.005, equil=10000, stride=200, samples=500)
CONVERSION = .0004184  # kcal/mol/A/Da -> A/fs^2
KB = .00198720425864


def base(s):
    y = embed(s.mol, 1)
    return s.rotate(y, np.pi-s.angles(y))


def md_frames(s, seed, dt, temperature, friction, equil, stride, samples):
    """BAOAB Langevin, no constraints. Integrate in Å, fs, Da."""
    rng = np.random.default_rng(seed)
    y = embed(s.mol, seed)
    if y is None:
        y = base(s)
    r = minimize(s, y)
    if r.reason:
        raise ValueError(r.reason)
    x = r.x.copy()
    m = s.at(x)
    f = s.field(m)
    inv = CONVERSION/s.mass[:,None]
    std = np.sqrt(KB*temperature*inv)
    decay = np.exp(-dt*friction)
    noise = np.sqrt(1-decay**2)*std
    v = rng.normal(size=x.shape)*std
    def accel():
        pos = x.ravel().tolist()
        f.CalcEnergy(pos)  # refresh RDKit distances before each force evaluation
        return -inv*np.asarray(f.CalcGrad(pos)).reshape(x.shape)
    a = accel()
    frames, temps = [], []
    for i in range(1, equil+stride*samples+1):
        v += .5*dt*a
        x += .5*dt*v
        v = decay*v+noise*rng.normal(size=x.shape)
        x += .5*dt*v
        a = accel()
        v += .5*dt*a
        if i>equil and (i-equil)%stride==0:
            x -= np.average(x, axis=0, weights=s.mass)
            if not np.isfinite(x).all():
                raise ValueError("MD diverged")
            frames.append(x.copy())
            temps.append(np.mean(v*v/inv)/KB)
    return np.array(frames), np.array(temps)


def write_npz(path, **data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **data)
    tmp.replace(path)


def pack(results):
    return {key:np.array([getattr(r,key) if getattr(r,key) is not None else np.nan
                          for r in results]) for key in
            ('x','reason','initial','energy','residual','energies','gradients','iterations')}


def validate(job):
    n, i, angles = job
    s = VacuumDiol(n)
    x = base(s)
    x = s.rotate(x, angles-s.angles(x))
    a,b = s.relax(x),minimize(s,x)
    row = dict(n=n,i=i,native=a.reason,counted=b.reason,gradients=b.gradients,
               energy=b.energy,native_energy=a.energy,residual=b.residual)
    if not a.reason and not b.reason:
        row.update(rmsd=distances(b.x[s.path],[a.x[s.path]])[0],
                   same_bin=label(s.angles(a.x))[0]==label(s.angles(b.x))[0])
    return row


def validation():
    jobs = [(4,i,np.array(t)) for i,t in enumerate(product(TARGETS,repeat=5))]
    jobs += [(8,i,t) for i,t in enumerate(np.random.default_rng(9001).uniform(-np.pi,np.pi,(128,9)))]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(validate,jobs,chunksize=4))
    save(ROOT/'validation.json',rows)
    for n in (4,8):
        good = [r for r in rows if r['n']==n and 'rmsd' in r]
        print(n,len(good),sum(r['rmsd']<=.25 for r in good),sum(r['same_bin'] for r in good),
              max(r['residual'] for r in good),max(abs(r['energy']-r['native_energy']) for r in good))
    # Reoptimize all 50 frozen structures, not only the staggered-start subset.
    s = VacuumDiol(4)
    diffs = []
    for row in json.loads(Path('runs/amplitude/reference.json').read_text())['refs']:
        x = np.array(row['x'])
        r = minimize(s,x)
        if r.reason or abs(r.energy-row['energy'])>1e-5:
            raise ValueError('stationary minimum changed')
        diffs.append(abs(r.energy-row['energy']))
    print('maximum energy change on 50',max(diffs))


def process(job):
    source, index, targets = job
    path = ROOT/'sources'/f'{source}-{index:04d}.npz'
    if path.exists():
        return
    s = VacuumDiol(8)
    extra = {}
    if source=='md':
        frames, temperatures = md_frames(s,9110+index,**MD)
        extra.update(temperatures=temperatures, frames=frames)
    else:
        x = base(s)
        a = s.angles(x)
        frames = [s.rotate(x,t-a) for t in targets]
        extra.update(targets=targets)
    results = [minimize(s,y) for y in frames]
    write_npz(path,**pack(results),**extra)


def run():
    if not (ROOT/'validation.json').exists():
        raise ValueError('run validation first')
    (ROOT/'sources').mkdir(exist_ok=True)
    full = np.array(list(product(TARGETS,repeat=9)))
    # Uniform sample without replacement from the 6^9 half-step product.
    idx = np.random.default_rng(9100).choice(6**9, size=8192, replace=False)
    shifted = np.deg2rad(60*np.array(np.unravel_index(idx,(6,)*9)).T-150)
    jobs = [('md',i,None) for i in range(8)]
    for name,targets in [('grid',full),('shifted',shifted)]:
        jobs.extend((name,i,targets[j:j+BATCH]) for i,j in enumerate(range(0,len(targets),BATCH)))
    files = [Path(__file__),*sorted(Path('src/PyConSolv/sampling').glob('*.py'))]
    config = dict(base=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  digest={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
                  os=platform.platform(),cpu=next(a for a in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in a),
                  python=sys.version,rdkit=rdBase.rdkitVersion,numpy=np.__version__,scipy=scipy.__version__,
                  counts=dict(grid=len(full),shifted=len(shifted),md=8*MD['samples']),md=MD,
                  workers=WORKERS,threads=1,model='MMFF94 constant dielectric 1; kcal/mol, A, Da, fs',
                  optimizer='L-BFGS-B m=15 factr=10 pgtol=1e-5 maxiter=1000 final max component <=1e-3')
    p = ROOT/'manifest.json'
    if p.exists() and json.loads(p.read_text())!=config:
        raise ValueError("reference mismatch")
    save(p,config)
    t = clock()
    with ProcessPoolExecutor(WORKERS) as pool:
        for i,_ in enumerate(pool.map(process,jobs)):
            if i%20==0:print(i,len(jobs),round(clock()-t,1),flush=True)
    print('done',clock()-t)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True,parents=True)
    {'validate':validation,'generate':run}[sys.argv[1]]()
