"""Exploratory recorded-cost replay. No new candidate generation or model fitting."""
from m3_methods import ROOT,S,cluster
import pandas as pd
import numpy as np
from time import process_time

def replay():
    paths=pd.read_csv(ROOT/'paths.csv')
    rows=[]
    for k,m in S.items():
        src=m['rows']
        begin=process_time()
        n=cluster(k,src,'mm')
        classify=process_time()-begin
        mmcost=sum(b['cpu'] for b in src)+classify
        groups=np.array([b['cid'] for b in src])
        reps=np.array([min((b for b in src if b['cid']==j),key=lambda b:b['E'])['i'] for j in range(n)])
        for method in ('vac','water','chloroform'):
            frame=paths[(paths.k==k)&(paths.method==method)].copy()
            frame.loc[frame.rel>3,'cid']=-1
            g=frame[frame.arm=='mm'].sort_values('i').iloc[reps]
            direct=frame[frame.arm=='raw'].sort_values('i')
            common=mmcost+g.cpu.sum()
            a=set(g.cid)-{-1}
            y=direct.cid.to_numpy()
            c=direct.cpu.to_numpy()
            known=frame[frame.cid>=0].cid.nunique()
            rng=np.random.default_rng(59172)
            budgets=np.array([common,2*common,c.sum()])
            acc=[]
            for _ in range(500):
                order=rng.permutation(len(y))
                cost=np.cumsum(c[order])
                groups_seen=y[order]
                hit=lambda b:set(groups_seen[cost<=b+1.e-7])-{-1}
                acc.append([(len(hit(b)),len(a|hit(b-common))) for b in budgets])
            for b,(v,w) in zip(budgets,np.mean(acc,axis=0)):
                rows.append(dict(k=k,method=method,known=known,sources=n,dedup_hits=len(a),
                             dedup_cpu=common,budget=b,direct=v,dedup_then_direct=w))
    pd.DataFrame(rows).to_csv(ROOT/'cost.csv',index=False)
if __name__=='__main__': replay()
