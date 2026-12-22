"""Descriptive analysis. Each target has its own zero and union of observed classes."""
from m3_methods import ROOT,S,METHODS,cluster,sources,jobs,shape,same
import numpy as np
from scipy.stats import spearmanr
from scipy.special import comb
from pathlib import Path
import pandas as pd
import json,sys

def read(method):
    expected=set(jobs(method))
    data={}
    for path in sorted((ROOT/method).glob('*/*.json')):
        r=json.loads(path.read_text())
        key=(r['k'],r['i'],r['arm'],r['method'])
        if key in expected:
            assert key not in data
            data[key]=r
    if set(data)!=expected: raise ValueError(f"{method}: missing {len(expected-set(data))}")
    return data

def ok(r):
    return 'E' in r and r.get('freq',1)>0

def stats(r):
    return dict(n=len(r),failed=sum('error' in b for b in r),nonpositive=sum(b.get('freq',1)<=0 for b in r),
                cpu=sum(b['cpu'] for b in r),wall=sum(b['wall'] for b in r))

def match_budget(costs,labels,rep=500):
    # Both paths see the same proposal order. A proposal crossing the budget gets no credit.
    rng=np.random.default_rng(134209)
    budget=min(costs.sum(axis=1))
    out=[]
    for _ in range(rep):
        order=rng.permutation(costs.shape[1])
        out.append([len(set(y[order][np.cumsum(x[order])<=budget+1e-8])-{-1}) for x,y in zip(costs,labels)])
    return budget,*np.mean(out,axis=0)

def paired():
    contrasts=[]; mapping=[]; checks=[]; noise=[]; losses=[]
    for method in METHODS:
        data=read(method)
        for k,m in S.items():
            n=len(m['rows'])
            arm={a:[data[k,i,a,method] for i in range(n)] for a in ('raw','mm')}
            allrows=arm['raw']+arm['mm']
            good=list(filter(ok,allrows))
            zero=min(r['E'] for r in good)
            for cut in [.20,.30,.25]:
                cluster(k,good,cut=cut)
                for window in (2.,3.,4.):
                    def label(r):
                        return r['cid'] if ok(r) and r['E']<=zero+window else -1
                    y=np.array([[label(r) for r in rows] for rows in arm.values()])
                    a,b=[set(labels)-{-1} for labels in y]
                    union=a|b
                    if cut==.25 and window==3:
                        for c in sorted(a^b):
                            group=[r for r in good if label(r)==c]
                            g=min(group,key=lambda r:r['E'])
                            losses.append(dict(method=method,k=k,cid=c,only=g['arm'],hits=len(group),
                                i=g['i'],rel=g['E']-zero,freq=g['freq'],kind=g['kind']))
                        primary=y
                    contrasts.append(dict(method=method,k=k,cut=cut,window=window,known=len(union),
                        direct=len(a),after_mm=len(b),direct_only=len(a-b),mm_only=len(b-a),
                        random_only=len(union-{label(r) for r in good if r['kind']!='random'}),
                        grid_only_known=len({label(r) for r in good if r['kind']=='grid'}-{-1})))
            costs=np.array([[r['cpu'] for r in rows] for rows in arm.values()])
            costs[1]+=np.array([r['cpu'] for r in m['rows']])
            budget,x1,x2=match_budget(costs,primary)
            checks.append(dict(method=method,k=k,budget=budget,direct=x1,after_mm=x2,
                               direct_cpu=costs[0].sum(),mm_cpu=costs[1].sum()))
            for a,rows in arm.items():
                changed=tested=0
                for r in rows:
                    i=r['i']
                    mapping.append(dict(method=method,k=k,i=i,arm=a,kind=r['kind'],
                        cid=r['cid'] if ok(r) else -1,rel=r.get('E',np.nan)-zero,
                        freq=r.get('freq'),error=r.get('error'),cpu=r['cpu']))
                    if i%10==0:
                        t=data[k,i,a+'_j',method]
                        if ok(r) and ok(t):
                            tested+=1
                            changed+=int(abs(t['E']-r['E'])>.1 or not same(
                                shape(t['x'],m['path']),shape(r['x'],m['path']),k!='ME'))
                noise.append(dict(k=k,method=method,arm=a,**stats(rows),jitter_valid=tested,jitter_changed=changed))
    for name,val in [('paired',contrasts),('paths',mapping),('matched',checks),('noise',noise),('unique',losses)]:
        pd.DataFrame(val).to_csv(ROOT/(name+'.csv'),index=False)

def random_hits(counts,n,take):
    return sum(1-comb(n-c,take)/comb(n,take) for c in counts)

def ranking():
    methods=['vac','water','chloroform','gx','mace','dft']
    data={a:read(a) for a in methods}
    ranks=[]; scores=[]; table=[]; coverage=[]; timings=[]
    for k,m in S.items():
        src=sources(k)
        ids=[r['i'] for r in src]
        n=len(ids)
        rows={'MMFF':src,**{a:[data[a][k,i,'mm',a] for i in ids] for a in methods}}
        for a,b in rows.items():
            if a!='MMFF':
                cluster(k,list(filter(ok,b)))
                timings.append(dict(k=k,method=a,**stats(b)))
            zero=min(r['E'] for r in b if ok(r))
            for r in b:
                r['rel']=r['E']-zero if ok(r) else np.nan
                if a!='MMFF':
                    x=shape(m['rows'][r['i']]['mm'],m['path'])
                    y=shape(r['x'],m['path']) if ok(r) else None
                    if y is not None:
                        u,_,v=np.linalg.svd(x.T@y)
                        r['displacement']=np.mean(np.sum((x@u@v-y)**2,axis=1))**.5
        for j,i in enumerate(ids):
            for a,b in rows.items():
                r=b[j]
                table.append(dict(k=k,i=i,method=a,rel=r['rel'],cid=r.get('cid',-1),
                    freq=r.get('freq'),displacement=r.get('displacement'),error=r.get('error')))
        for target in methods:
            g=rows[target]
            ref=np.array([r['rel'] for r in g])
            classes=np.array([r['cid'] if r['rel']<=3 else -1 for r in g])
            known,counts=np.unique(classes[classes>=0],return_counts=True)
            for a,b in rows.items():
                if a==target or (target!='dft' and a!='MMFF'): continue
                x=np.array([r['rel'] for r in b])
                valid=np.isfinite(x)&np.isfinite(ref)
                ii,jj=np.triu_indices(n,1)
                mask=valid[ii]&valid[jj]&(abs(ref[ii]-ref[jj])>.3)
                flips=((x[ii]-x[jj])*(ref[ii]-ref[jj])<0)&mask
                order=np.argsort(x,kind='stable')
                order=order[np.isfinite(x[order])]
                ranks.append(dict(k=k,source=a,target=target,n=n,paired=int(valid.sum()),
                    rho=spearmanr(x[valid],ref[valid]).statistic,flips=int(flips.sum()),pairs=int(mask.sum()),
                    best_source_target=ref[order[0]],known=len(known),all_basins=len(set(r['cid'] for r in g if ok(r))),
                    target_best_rank=next((i+1 for i,j in enumerate(order) if classes[j]==0),None)))
                def hits(idx):
                    return len(set(classes[idx])-{-1})
                for t in range(1,n+1):
                    idx=order[:t]
                    coverage.append(dict(k=k,target=target,source=a,take=t,actual=len(idx),
                        known=len(known),hits=hits(idx),expected_random=random_hits(counts,n,len(idx))))
                for window in [1,2,3,4,5]:
                    idx=np.where(x<=window)[0]
                    scores.append(dict(k=k,target=target,source=a,window=window,kept=len(idx),n=n,
                        known=len(known),hits=hits(idx),best=bool(0 in classes[idx])))
    for name,val in [('rank',ranks),('windows',scores),('sources',table),('coverage',coverage),('timings',timings)]:
        pd.DataFrame(val).to_csv(ROOT/(name+'.csv'),index=False)

if __name__=='__main__':
    for name in sys.argv[1:] or ['paired','ranking']:
        {'paired':paired,'ranking':ranking}[name]()
