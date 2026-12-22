"""Time screening with optimization only, charging validation on the first arrival per geometry."""
import numpy as np
import pandas as pd
import json,tempfile,subprocess,shutil
from m3_methods import ROOT,S,METHODS,sources,xyz,cpu,Path,ProcessPoolExecutor,readxyz,shape,same,cluster

def timed(task):
    k,method,i,arm=task
    m=S[k]
    coord=xyz(m['symbols'],m['rows'][i][arm])
    ref=json.loads((ROOT/method/k/f"{arm}-{i:03}.json").read_text())
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        d=Path(tmp)
        (d/'input.xyz').write_text(f"{len(m['symbols'])}\n\n"+coord)
        begin=cpu()
        res=subprocess.run([shutil.which("xtb"),'input.xyz','--gfn','2','--opt','vtight',*METHODS[method]],
                           cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=300)
        cost=cpu()-begin
        r=dict(k=k,method=method,i=i,arm=arm,opt=cost,full=ref['cpu'],valid='E' in ref)
        if 'E' in ref:
            y=readxyz(d/'xtbopt.xyz',m['symbols'])
            r['difference']=float(np.max(abs(y-ref['x'])))
            r['same_endpoint']=bool(same(shape(y,m['path']),shape(ref['x'],m['path']),k!='ME'))
            r['x']=ref['x']
            r['E']=ref['E']
            r['freq']=ref['freq']
        return r

def analysis(rows):
    results=[]
    for k,m in S.items():
        begin=cpu()
        cluster(k,m['rows'],'mm')
        overhead=cpu()-begin+sum(r['cpu'] for r in m['rows'])
        for method in METHODS:
            groups=[[r for r in rows if r['method']==method and r['k']==k and r['arm']==a] for a in ('raw','mm')]
            valid=[r for g in groups for r in g if r['valid']]
            start=cpu()
            cluster(k,valid)
            seconds=(cpu()-start)/len(valid)
            e0=min(r['E'] for r in valid if r['freq']>0)
            for r in valid:
                r['hit']=r['freq']>0 and r['E']<=e0+3
            # Estimate the incremental validation cost by paired median per molecule and medium.
            h=max(0,np.median([r['full']-r['opt'] for r in valid]))
            def replay(g,idx,limit):
                cost=0.; tested=set(); hits=set()
                for j in idx:
                    r=g[j]
                    cost+=r['opt']+seconds
                    if not r['valid']: continue
                    if r['cid'] not in tested:
                        cost+=h
                        tested.add(r['cid'])
                        if cost>limit: break
                        if r['hit']: hits.add(r['cid'])
                return len(hits),cost
            a,b=groups
            y,c=replay(b,range(len(b)),np.inf)
            limit=c+overhead
            rng=np.random.default_rng(59172)
            expectation=np.mean([replay(a,rng.permutation(len(a)),limit)[0] for _ in range(500)])
            results.append(dict(k=k,method=method,budget=limit,hess_est=h,mm=y,direct=expectation))
    print(pd.DataFrame(results).to_string(index=False))
    pd.DataFrame(results).to_csv(ROOT/'dedup.csv',index=False)

if __name__=='__main__':
    items=[]
    for k,m in S.items():
        subset=sources(k)
        for method in METHODS:
            items.extend((k,method,r['i'],'raw') for r in m['rows'])
            items.extend((k,method,r['i'],'mm') for r in subset)
    np.random.default_rng(81425).shuffle(items)
    with ProcessPoolExecutor(5) as pool:
        rows=list(pool.map(timed,items))
    (ROOT/'opt_only.json').write_text(json.dumps(rows))
    analysis(rows)
