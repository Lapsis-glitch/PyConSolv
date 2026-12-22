"""Recount raw attempts and probe sensitivity to the Gaussian coupling."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark_sampling import system,reference,curvature,propose,record,save
from PyConSolv.sampling.molecule import distances

def audit(root):
    a=pd.read_csv(root/'attempts.csv',keep_default_na=False)
    grid=pd.read_csv(root/'reference.csv',keep_default_na=False)
    scores=pd.read_csv(root/'by_seed.csv')
    report=[]
    for name in ['hexane','octane']:
        g=grid[(grid.system==name)&(grid.status=='ok')].copy()
        g.energy=g.energy.astype(float)
        cutoff=g.energy.min()+3
        known=set(g[g.energy<=cutoff].label)
        b=a[a.system==name].copy()
        assert np.allclose(b.cumulative_s,b.warm_s+b.setup_s)
        b['valid']=(b.status=='ok')&(pd.to_numeric(b.energy,errors='coerce')<=cutoff)&b.label.isin(known)
        for row in scores[(scores.system==name)&(scores.axis=='attempt')].itertuples():
            part=b[(b.seed==row.seed)&(b.method==row.method)&(b.attempt<=row.budget)&b.valid]
            assert abs(part.label.nunique()/len(known)-row.recall)<1e-10
        s=system(name)
        x=reference(s).x
        c=curvature(s,x)
        # Unique PSD square root gives identical marginal covariance but pairs
        # nearby moves in rotor space, independent of eigenvector sign choices.
        eig,U=np.linalg.eigh(c.K)
        A=(U/np.sqrt(eig))@U.T
        assert np.allclose(A@A.T,np.linalg.inv(c.K))
        alternative=[]
        for seed in sorted(b.seed.unique()):
            for i in range(1,33):
                rng=np.random.default_rng([int(seed),len(s.q)+3,i])
                move=propose(s,x,'full',rng,A)
                r=record(s,s.relax(move.x))
                alternative.append(dict(seed=int(seed),attempt=i,increments=move.increments,**r))
        save(root/f'{name}-symmetric.json',alternative)
        alt=pd.DataFrame(alternative)
        alt=alt[(alt.reason=='')&(alt.energy<=cutoff)&alt.label.isin(known)]
        base=b[(b.attempt<=32)&b.valid]
        gaussian=base[base.method=='gaussian'].groupby('seed').label.nunique()
        delta=(alt.groupby('seed').label.nunique()-gaussian)/len(known)
        print(name,'PSD minus Gaussian',delta.mean(),delta.std(),delta.tolist())
        clean=base[pd.to_numeric(base.initial)<=1000]
        print('lost classes',base.groupby(['method','seed']).label.nunique().sub(clean.groupby(['method','seed']).label.nunique(),fill_value=0).groupby('method').sum().to_dict())
        for control in ['gaussian','etkdg']:
            sub=b[b.method.isin(['full',control])]
            limit=int(sub.groupby(['method','seed']).cumulative_s.max().min()*1000)
            for ms in range(1,limit+1):
                counts=sub[sub.valid&(sub.cumulative_s<=ms/1000)].groupby(['method','seed']).label.nunique().groupby('method').sum()
                report.append(dict(system=name,control=control,ms=ms,delta=(counts.get('full',0)-counts.get(control,0))/(len(gaussian)*len(known)),full_attempts=sum((sub.method=='full')&(sub.cumulative_s<=ms/1000))/len(gaussian)))
        reps=g[g['rep0.25'].astype(str)=='True']
        raw=json.loads((root/f'{name}-grid.json').read_text())
        xyz=[np.array(raw[int(key.split('-')[-1])]['x'])[:len(s.q)+3] for key in reps.id]
        pairs=[(d,i,j) for i,x in enumerate(xyz) for j,d in enumerate(distances(x,xyz)) if j>i]
        d,i,j=min(pairs)
        print('closest',reps.label.iloc[i],reps.label.iloc[j],d)
    df=pd.DataFrame(report)
    df.to_csv(root/'cold_audit.csv',index=False)
    for k,g in df.groupby(['system','control']):
        print(k,'last',g.tail(1).values,'first positive',g[g.delta>0].head(1).values)
if __name__=='__main__':audit(Path(sys.argv[1]))
