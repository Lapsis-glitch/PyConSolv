"""Post hoc shifted six-state grid and independent nearest-reference audit."""
from diol import diol, start, describe, checkpoint, Path, SEEDS, json, np, product, sys, curvature
from analyze_sampling import write
from rdkit import Chem
from PyConSolv.sampling.molecule import distances
import pandas as pd


def audit(root):
    s=diol()
    def load(stem):
        return json.loads((root/(stem+'.json')).read_text())
    original=load('grid')
    cut=min(r['energy'] for r in original if not r['reason'])+3
    def dense():
        base=start(s,np.full(5,np.pi))
        angles=s.angles(base)
        results=[]
        for i,a in enumerate(product(np.deg2rad(np.arange(-150,180,60)),repeat=5)):
            r=describe(s,s.relax(s.rotate(base,a-angles)))
            if r['reason'] or r['energy']>cut:r.pop('x')
            results.append(dict(id=f'd{i}',targets=a,**r))
        return results
    extra=checkpoint(root/'dense.json',dense)
    print('dense accepted',sum(not r['reason'] for r in extra),
          'minimum',min(r['energy'] for r in extra if not r['reason']))
    def low(rows):
        return sorted([r for r in rows if not r['reason'] and r['energy']<=cut],key=lambda r:r['energy'])
    reps=[]
    def add(rows):
        for r in low(rows):
            x=np.array(r['x'])[s.path]
            if not reps or min(distances(x,reps))>.25:reps.append(x)
    add(original)
    n=len(reps)
    add(extra)
    print('reference and expanded',n,len(reps))
    attempts=[]
    for seed in SEEDS:
        for r in load(f'seed-{seed}'):
            if not r['reason'] and r['energy']<=cut:
                r['id']=f"{r['parent']}-{r['method']}-{seed}-{r['attempt']}"
                attempts.append(r)
    outside=[]
    checks=[]
    for r in low(attempts):
        x=np.array(r['x'])
        d=distances(x[s.path],reps)
        r['primary']=int(d[:n].argmin()) if d[:n].min()<=.25 else None
        r['expanded']=int(d.argmin()) if d.min()<=.25 else None
        if r['primary'] is not None:continue
        if outside and min(distances(x[s.path],outside))<.15:continue
        outside.append(x[s.path])
        c=curvature(s,x)
        checks.append(dict(id=r['id'],label=r['label'],energy=r['energy'],oo=r['oo'],dha=r['dha'],
                           primary_A=d[:n].min(),expanded_A=d.min(),min_cart=c.cart[0].min(),
                           min_torsion=c.torsion[0].min(),gradient=r['residual']))
    print(pd.DataFrame(checks).to_string(index=False))
    pd.DataFrame(checks).to_csv(root/'outside_audit.csv',index=False)
    b=pd.DataFrame(attempts)
    keys=['parent','method','seed']
    score=pd.read_csv(root/'by_seed.csv')
    score=score[(score.axis=='cold')&(score.budget==.1)].set_index(keys)
    hits=b[b.cold<=.1].groupby(keys)
    score['independent']=hits.primary.nunique()/n
    score['expanded']=hits.expanded.nunique()/len(reps)
    assert np.allclose(score.independent,score.recall)
    score.to_csv(root/'expanded.csv')
    print(score.groupby(['parent','method'])[['independent','expanded']].mean())
    print('unmatched after expansion',b.expanded.isna().sum())


if __name__=='__main__':
    audit(Path(sys.argv[1]))
