"""Exploratory follow-ups suggested by the independent critiques."""
from m3_methods import ROOT,S,shape,same,cluster
from m3_analyze import read,ok,random_hits
import numpy as np
import pandas as pd
import json

def bond(m,x):
    """Geometric OH...O flag, not an interaction energy."""
    p=m['path']
    oxy=[i for i in p if m['symbols'][i]=='O']
    a=np.asarray(x)
    for h in (p[0],p[-1]):
        if m['symbols'][h]!='H': continue
        donor=p[1] if h==p[0] else p[-2]
        acceptor=next(o for o in oxy if o!=donor)
        u=a[donor]-a[h]
        v=a[acceptor]-a[h]
        if np.linalg.norm(v)<=2.5 and np.dot(u,v)<=-.5*np.linalg.norm(u)*np.linalg.norm(v):
            return True
    return False

def sensitivity():
    t=pd.read_csv(ROOT/'sources.csv')
    curves=[]; desc=[]; rescue=[]
    for k,m in S.items():
        g=t[(t.k==k)&(t.method=='dft')&t.rel.notna()]
        ids=g.i.to_list()
        def fetch(method,i,arm='mm'):
            return json.loads((ROOT/method/k/f'{arm}-{i:03}.json').read_text())
        dft=[fetch('dft',i) for i in ids]
        for method in ['MMFF','vac','gx','mace','water','chloroform']:
            s=t[(t.k==k)&(t.method==method)].set_index('i').loc[ids]
            energies=s.rel.to_numpy()
            valid=np.isfinite(energies)
            bonds=[];matches=[]
            for j,i in enumerate(ids):
                if not valid[j]: continue
                x=m['rows'][i]['mm'] if method=='MMFF' else fetch(method,i)['x']
                y=dft[j]['x']
                bonds.append(bond(m,x)==bond(m,y))
                matches.append(same(shape(x,m['path']),shape(y,m['path']),k!='ME'))
            desc.append(dict(k=k,method=method,valid=len(bonds),matches=sum(matches),
                             OH_flag_agree=sum(bonds) if k!='DME' else None))
            rng=np.random.default_rng(81459)
            cids=g.cid.to_numpy()
            # Randomly select exactly one source per DFT class before ranking.
            c=np.unique(cids)
            samples=np.stack([rng.choice(np.flatnonzero(cids==j),size=2000) for j in c],axis=1)
            proxy=energies[samples]
            order=np.argsort(proxy,axis=1)
            null=np.argsort(rng.random(samples.shape),axis=1)
            for w in [2.,3.,4.]:
                targets=np.array([g.rel[cids==j].min()<=w for j in c])
                if not targets.any(): continue
                for frac in [.25,.5,.75]:
                    take=int(np.ceil(len(c)*frac))
                    sel=order[:,:take]
                    observed=(targets[sel]&np.isfinite(np.take_along_axis(proxy,sel,axis=1))).sum(axis=1)
                    perm=targets[null[:,:take]].sum(axis=1)
                    curves.append(dict(k=k,method=method,window=w,fraction=frac,classes=len(c),
                              known=targets.sum(),take=take,hits=observed.mean(),random=take*targets.mean(),
                              null025=np.quantile(perm,.025),null975=np.quantile(perm,.975),
                              excess_pp=100*(observed.mean()/targets.sum()-take/len(c))))
        zero=min(r['E'] for r in dft)
        for cut in [.2,.25,.3]:
            cluster(k,dft,cut=cut)
            for file in sorted((ROOT/'dft'/k).glob('gfn-*.json')):
                i=int(file.stem.split('-')[1])
                for a in ('raw','gfn','mm'):
                    r=fetch('dft',i,a) if a!='mm' else None
                    if a=='mm':
                        # This exact MMFF proposal may have been collapsed to a representative.
                        cluster(k,m['rows'],'mm')
                        c=m['rows'][i]['cid']
                        rep=min([b for b in m['rows'] if b['cid']==c],key=lambda b:b['E'])
                        r=fetch('dft',rep['i'])
                    row=dict(k=k,i=i,cut=cut,arm=a,freq=r.get('freq'),error=r.get('error'))
                    if ok(r):
                        match=[v['cid'] for v in dft if abs(r['E']-v['E'])<=.1 and
                              same(shape(r['x'],m['path']),shape(v['x'],m['path']),k!='ME',cut)]
                        row.update(rel=r['E']-zero,matched=min(match,default=-1))
                    rescue.append(row)
    for file,rows in [('balanced',curves),('agreement',desc),('rescue',rescue)]:
        pd.DataFrame(rows).to_csv(ROOT/(file+'.csv'),index=False)

if __name__=='__main__': sensitivity()
