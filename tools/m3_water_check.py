"""Audit the water experiment and repeat paired novel targets at tighter settings."""
import json,re,gzip,tempfile,shutil,subprocess
from m3_methods import ROOT,S,xyz,readxyz,cluster,ProcessPoolExecutor,Path,connected,cpu,shape,same
from m3_water import W
import numpy as np
import pandas as pd

def tighten(j):
    old=json.loads((W/f"{j:03}.json").read_text())
    path=W/'fine'/f'{j:03}.json'
    if path.exists(): return json.loads(path.read_text())
    s=S[old['k']]['symbols']
    inp='! r2SCAN-3c CPCM(water) DEFGRID3 VeryTightSCF VeryTightOpt Freq\n%maxcore 1000\n* xyz 0 1\n'+xyz(s,old['x'])+'*\n'
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        d=Path(tmp)
        (d/'fine.inp').write_text(inp)
        start=cpu()
        res=subprocess.run([shutil.which("orca"),'fine.inp'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=d,timeout=2400)
        log=res.stdout.decode(errors='replace')
        path.with_suffix('.log.gz').write_bytes(gzip.compress(res.stdout))
        assert 'THE OPTIMIZATION HAS CONVERGED' in log and 'ORCA TERMINATED NORMALLY' in log and 'CPCM Dielectric' in log
        f=[float(v) for v in re.findall(r'^\s*\d+:\s+([-\d.]+) cm\*\*-1',log,re.M)]
        assert len(f)==3*len(s)
        y=readxyz(d/'fine.xyz',s)
        assert connected(S[old['k']],y)
        r=dict(id=int(j),k=old['k'],x=y.tolist(),cpu=cpu()-start,freq=min(sorted(f,key=abs)[6:]),
               E=float(re.findall(r'FINAL SINGLE POINT ENERGY\s+([-\d.]+)',log)[-1])*627.509474)
        path.write_text(json.dumps(r))
        return r

def main():
    df=pd.read_csv(W/'classes.csv')
    audit=pd.read_csv(W/'audit.csv')
    assert len(audit)==119 and audit.id.nunique()==119
    jobs=json.loads((W/'jobs.json').read_text())
    records=[]
    repeats={}
    for (k,cut),t in df.groupby(['k','cut']):
        low=t[t.rel<=3]
        mm=set(t[t.arm=='mm'].cid)
        both=[]
        for i,pair in low[low.arm!='mm'].groupby('i'):
            if len(pair)==2 and pair.cid.nunique()==1 and pair.cid.iloc[0] not in mm:
                both.append(int(pair.cid.iloc[0]))
                if cut==.25:
                    ids=[int(j) for j in pair.job]
                    repeats[k,int(i)]=(ids,int(t.loc[t.rel.idxmin(),'job']))
        records.append(dict(k=k,cut=cut,known=low.cid.nunique(),mm=low[low.arm=='mm'].cid.nunique(),
                            additional=len(set(low.cid)-mm),paired=len(set(both))))
    out=pd.DataFrame(records)
    out.to_csv(W/'summary.csv',index=False)
    print(out.to_string(index=False),flush=True)
    (W/'fine').mkdir(exist_ok=True)
    tasks=sorted({j for ids,ref in repeats.values() for j in [*ids,ref]})
    with ProcessPoolExecutor(12) as pool:
        fine={r['id']:r for r in pool.map(tighten,tasks)}
    confirmed=[]
    for (k,i),(ids,ref) in repeats.items():
        p=S[k]['path']
        a,b=[fine[j] for j in ids]
        def match(x,y):
            return same(shape(x['x'],p),shape(y['x'],p),k!='ME')
        original=[json.loads((W/f"{j:03}.json").read_text()) for j in ids]
        control=[json.loads((W/f"{t['id']:03}.json").read_text()) for t in jobs if t['k']==k and t['arm']=='mm']
        delta=max(a['E'],b['E'])-fine[ref]['E']
        confirmed.append(dict(k=k,i=i,delta=delta,minimum_frequency=min(a['freq'],b['freq']),
                              confirmed=delta<=3 and min(a['freq'],b['freq'],fine[ref]['freq'])>0 and
                              abs(a['E']-b['E'])<=.1 and match(a,b) and all(match(x,y) for x,y in zip((a,b),original))
                              and not any(match(x,c) for x in (a,b) for c in control if c.get('freq',-1)>0)))
    pd.DataFrame(confirmed,columns=['k','i','delta','minimum_frequency','confirmed']).to_csv(W/'fine.csv',index=False)
    print(confirmed)

if __name__=='__main__': main()
