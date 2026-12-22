"""MMFF94 1,4-butanediol experiment with both OH torsions explicit."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'

import argparse, hashlib, json, platform, subprocess, sys
from itertools import product
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdMolTransforms
from PyConSolv.sampling.molecule import System, TARGETS, Result, distances, embed, label
from PyConSolv.sampling.modes import curvature, propose
from benchmark_sampling import record, validation, save, checkpoint


def diol():
    s=System(Chem.AddHs(Chem.MolFromSmiles("OCCCCO")))
    def hydroxyl(i):
        h,=[a for a in s.mol.GetAtomWithIdx(i).GetNeighbors() if a.GetAtomicNum()==1]
        return h.GetIdx()
    s.path=[hydroxyl(0),*range(6),hydroxyl(5)]
    s.q=[tuple(s.path[i:i+4]) for i in range(5)]
    return s


def describe(s,r):
    row=record(s,r)
    if not r.reason:
        m=s.at(r.x)
        angles=s.angles(r.x)
        oo=np.linalg.norm(r.x[0]-r.x[5])
        dha=max(rdMolTransforms.GetAngleDeg(m.GetConformer(),o,h,5-o)
                for o,h in [(0,s.path[0]),(5,s.path[-1])])
        row.update(oo=oo,dha=dha,contact=bool(oo<=3.2 and dha>=130),
                   backbone=label(angles[1:-1])[0],degrees=np.degrees(angles).tolist())
    return row


def start(s,targets):
    y=embed(s.mol,1)
    return s.rotate(y,targets-s.angles(y))


def enumerate_grid(s):
    base=start(s,np.full(5,np.pi))
    for j,targets in enumerate(product(TARGETS,repeat=5)):
        y=s.rotate(base,targets-s.angles(base))
        yield dict(id=f'g{j}',targets=targets,**describe(s,s.relax(y)))

METHODS=['full','diagonal','gaussian','staggered','etkdg10','etkdg1']
PARENTS={'extended':242,'folded':32}
SEEDS=list(range(7200,7220))
TIMES=[.025,.05,.1]


def factor(K,method):
    """Compare equal marginal variances with and without correlations."""
    eig,U=np.linalg.eigh(K)
    if min(eig)<=1e-7:
        raise ValueError('unstable parent')
    A=(U/np.sqrt(eig))@U.T
    if method=='diagonal':
        return np.diag(np.linalg.norm(A,axis=1))
    return A


def trial(parent,targets,seed,method):
    t0=clock()
    s=diol()
    graph=method.startswith('etkdg')
    if graph:
        params=AllChem.ETKDGv3()
        params.maxIterations=int(method[5:])
        params.numThreads=1
        params.pruneRmsThresh=-1.
    else:
        r=s.relax(start(s,targets))
        if r.reason:raise ValueError(r.reason)
        x=r.x
    built=clock()
    A=None
    if method in ('full','diagonal'):
        c=curvature(s,x)
        if c.cart[0].min()<=0:raise ValueError('saddle')
        A=factor(c.K,method)
    ready=clock()
    rows=[]
    reps=[]
    energies=[]
    while len(rows)<32 or rows[-1]['warm']<max(TIMES):
        i=len(rows)+1
        begin=clock()
        rng=np.random.default_rng([seed,1404,i])
        inc=[]
        if graph:
            m=Chem.Mol(s.mol)
            params.randomSeed=int(rng.integers(1,2**31-1))
            y=None if AllChem.EmbedMolecule(m,params)<0 else m.GetConformer().GetPositions()
        else:
            move=propose(s,x,'full' if A is not None else method,rng,A)
            y=move.x
            inc=move.increments
        proposed=clock()
        result=Result(None,'embedding') if y is None else s.relax(y)
        relaxed=clock()
        row=describe(s,result)
        gid=None
        if not result.reason:
            xyz=result.x[s.path]
            d=distances(xyz,reps) if reps else []
            if len(d) and min(d)<=.25:
                gid=int(np.argmin(d))
                if result.energy<energies[gid]:
                    reps[gid],energies[gid]=xyz,result.energy
            else:
                gid=len(reps)
                reps.append(xyz)
                energies.append(result.energy)
        end=clock()
        row.update(parent=parent,method=method,seed=seed,attempt=i,geometry=gid,
                   increments=list(inc),cold=end-t0,warm=end-ready,setup=ready-t0,
                   hessian=ready-built if A is not None else 0,proposal=proposed-begin,
                   relaxation=relaxed-proposed,identity=end-relaxed)
        rows.append(row)
    return rows


def run(root):
    root.mkdir(exist_ok=True,parents=True)
    files=[Path(__file__),Path('tools/benchmark_sampling.py'),*sorted(Path('src/PyConSolv/sampling').glob('*.py'))]
    config=dict(command='python '+' '.join(sys.argv),base=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                digest=hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest(),
                python=sys.version,os=platform.platform(),cpu=next(line for line in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in line),
                numpy=np.__version__,rdkit=rdBase.rdkitVersion,methods=METHODS,seeds=SEEDS,parents=PARENTS,threads=1,
                times=TIMES,attempts=32,primary='100 ms cold, 0.25 A proper reversal RMSD on H-O-C-C-C-C-O-H',
                model='MMFF94 kcal/mol A rad Da; 60 degrees expected RMS; 1e-4 A stencil; fixed grid minimum +3',
                rng='default_rng([seed,1404,i]); identical graph samples across parents')
    path=root/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=config:raise ValueError('restart mismatch')
    save(path,config)
    s=diol()
    grid=checkpoint(root/'grid.json',lambda:list(enumerate_grid(s)))
    for parent,index in PARENTS.items():
        r=s.relax(start(s,grid[index]['targets']))
        assert not r.reason and abs(r.energy-grid[index]['energy'])<1e-6
        v=validation(s,r)
        v['parent']=v.pop('trans')
        v['parent'].update(describe(s,r))
        assert min(v['cart'])>0 and min(v['torsion'])>0 and v['metric_rank']==5
        save(root/f'{parent}.json',v)
    for seed in SEEDS:
        def block():
            order=list(product(PARENTS,METHODS))
            np.random.default_rng(seed).shuffle(order)
            return [r for p,m in order for r in trial(p,grid[PARENTS[p]]['targets'],seed,m)]
        checkpoint(root/f'seed-{seed}.json',block)
        print(seed,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    run(parser.parse_args().output)
