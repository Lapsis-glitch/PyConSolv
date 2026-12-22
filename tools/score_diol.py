"""Offline geometry matching and paired comparisons for the diol experiment."""
from diol import diol, describe, PARENTS, METHODS, TIMES, SEEDS
import json, sys
from pathlib import Path
from itertools import groupby
import numpy as np
import pandas as pd
from rdkit import Chem
from analyze_sampling import pairwise, representatives, match, summarize, write
import matplotlib.pyplot as plt


def coords(rows,path):
    return np.array([np.array(r['x'])[path] for r in rows])


def analyze(root):
    s=diol()
    def load(stem):
        return json.loads((root/(stem+'.json')).read_text())
    def table(rows,name):
        pd.DataFrame(rows).drop(columns=['x'],errors='ignore').to_csv(root/(name+'.csv'),index=False)
    grid=load('grid')
    table(grid,'reference')
    ok=sorted([r for r in grid if not r['reason']],key=lambda r:r['energy'])
    cut=ok[0]['energy']+3
    low=[r for r in ok if r['energy']<=cut]
    ref={}
    for key,path,rad in [('recall',s.path,.25),('strict',s.path,.15),('heavy',list(range(6)),.25)]:
        x=coords(low,path)
        ids=representatives(pairwise(x,x),range(len(low)),rad)
        ref[key]=(path,rad,x[ids],[low[i] for i in ids])
    refs=ref['recall'][3]
    labels={r['label'] for r in refs}
    print('cut',cut,'reference sizes',[len(t[3]) for t in ref.values()])
    assert len(labels)==len(refs)
    with Chem.SDWriter(str(root/'reference.sdf')) as writer:
        for r in refs:write(writer,s,r,r['id'])
    attempts=[]
    scores=[]
    outside=[]
    reps={}
    for seed in SEEDS:
        for (parent,method),block in groupby(load(f'seed-{seed}'),lambda r:(r['parent'],r['method'])):
            rows=list(block)
            assert len(rows)>=32 and rows[-1]['warm']>=max(TIMES)
            assert all(abs(r['cold']-r['warm']-r['setup'])<1e-10 for r in rows)
            for r in rows:
                r['id']=f"{parent}-{method}-{seed}-{r['attempt']}"
                r['low']=not r['reason'] and r['energy']<=cut
                if r['increments']:r['rms2']=np.mean(np.square(r['increments']))
            attempts.extend(rows)
            hits=[r for r in rows if r['low']]
            geom={}
            for key,(path,rad,x,reference) in ref.items():
                y=coords(hits,path)
                geom[key]=pairwise(y,y),pairwise(y,x),rad
            D=geom['recall'][1]
            for i,r in enumerate(hits):
                k=D[i].argmin()
                r['nearest_A']=D[i,k]
                if r['nearest_A']>.25:
                    outside.append(r)
                else:
                    gid=refs[k]['id']
                    r['reference_match']=gid
                    if gid not in reps or reps[gid]['energy']>r['energy']:reps[gid]=r
            for axis,points in [('attempt',[1,4,8,16,32]),('cold',TIMES),('warm',TIMES)]:
                for point in points:
                    sub=[r for r in hits if r[axis]<=point]
                    order=sorted(range(len(sub)),key=lambda i:sub[i]['energy'])
                    stats=dict(parent=parent,method=method,seed=seed,axis=axis,budget=point,
                               attempted=sum(r[axis]<=point for r in rows),
                               bins=len(labels&{r['label'] for r in sub})/len(labels))
                    for key,(within,cross,rad) in geom.items():
                        idx=representatives(within,order,rad)
                        stats[key]=match(cross[idx],rad)/cross.shape[1]
                        if key=='recall':
                            stats['unique']=len(idx)
                            for group,mask in [('contacts',[r['contact'] for r in refs]),
                                               ('other_than_parent',[r['label']!=grid[PARENTS[parent]]['label'] for r in refs])]:
                                stats[group]=match(cross[idx][:,mask],rad)/sum(mask)
                    scores.append(stats)
    with Chem.SDWriter(str(root/'discovered.sdf')) as writer:
        for gid,r in reps.items():write(writer,s,r,gid+'-'+r['id'])
    novel=[]
    if outside:
        outside.sort(key=lambda r:r['energy'])
        y=coords(outside,s.path)
        with Chem.SDWriter(str(root/'outside.sdf')) as writer:
            for i in representatives(pairwise(y,y),range(len(y)),.15):
                r=outside[i]
                check=describe(s,s.relax(np.array(r['x'])))
                novel.append(dict(**r,recheck=check['reason'],delta=check['energy']-r['energy']))
                write(writer,s,r,r['id'])
    print('outside',len(outside),len(novel),'recovered',len(reps))
    table(novel,'outside')
    table(attempts,'attempts')
    a=pd.DataFrame(attempts)
    a=a[a.attempt<=32]
    a.groupby(['parent','method','reason']).size().rename('count').to_csv(root/'failures.csv')
    a.groupby(['parent','method']).agg(setup=('setup','median'),hessian=('hessian','median'),relaxation=('relaxation','mean'),rms_deg=('rms2',lambda x:np.degrees(np.sqrt(x.mean()))),minimum=('energy','min')).to_csv(root/'costs.csv')
    d=pd.DataFrame(scores)
    table(d,'by_seed')
    keys=['parent','method','axis','budget']
    metrics=['recall','heavy','strict','bins','attempted','contacts','unique','other_than_parent']
    table(summarize(d,keys,metrics),'summary')
    index=['parent','axis','budget','seed']
    frames=[]
    full=d[d.method=='full'].set_index(index)
    for m in METHODS[1:]:
        diff=full[metrics]-d[d.method==m].set_index(index)[metrics]
        frames.append(diff.assign(method=m).reset_index())
    paired=pd.concat(frames)
    table(paired,'full_minus_control')
    table(summarize(paired,keys,metrics),'paired_summary')
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharey=True)
    for line,parent in zip(axes,PARENTS):
        for ax,axis in zip(line,['attempt','cold','warm']):
            b=d[(d.parent==parent)&(d.axis==axis)]
            for m,block in b.groupby('method'):
                g=block.groupby('budget').recall.mean()
                ax.plot(g.index*(1 if axis=='attempt' else 1000),100*g.values,'.-',label=m)
            ax.set(xlabel='Attempts' if axis=='attempt' else axis+' time (ms)',ylabel=parent+' recall (%)',ylim=(0,None))
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8,ncol=2)
    fig.tight_layout()
    fig.savefig(root/'discovery.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    analyze(Path(sys.argv[1]))
