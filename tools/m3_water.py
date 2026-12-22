"""Follow-up to the vacuum probe. Freeze candidates and run blind CPCM-water classifications."""
from m3_methods import ROOT,S,xyz,readxyz,cluster,ProcessPoolExecutor,Path,connected,cpu,jobs
import numpy as np
import pandas as pd
import json,re,gzip,tempfile,shutil,subprocess,sys,hashlib
W=ROOT/'water_dft'

def freeze():
    W.mkdir(exist_ok=True)
    records=[dict(k=k,i=i,arm='mm',x=S[k]['rows'][i]['mm']) for k,i,_,_ in jobs('dft')]
    for r in pd.read_csv(ROOT/'confirmation.csv').query("method=='water' and only=='raw'").itertuples():
        k,i=r.k,r.i
        g=json.loads((ROOT/'water'/k/f'raw-{i:03}.json').read_text())
        records.extend([dict(k=k,i=i,arm='raw',x=S[k]['rows'][i]['raw']),dict(k=k,i=i,arm='gfn',x=g['x'])])
    assert len(records)==119
    np.random.default_rng(433018).shuffle(records)
    for j,r in enumerate(records): r['id']=j
    with (W/'jobs.json').open('x') as out: json.dump(records,out)
    (W/'lock.json').write_text(json.dumps({str(p.relative_to(ROOT.parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (W/'jobs.json',W/'plan.md',Path(__file__).absolute(),Path(__file__).with_name('m3_methods.py').absolute())}))

def run(r):
    s=S[r['k']]['symbols']
    dst=W/f"{r['id']:03}.json"
    if dst.exists(): return
    inp='! r2SCAN-3c TightSCF TightOpt CPCM(water) Freq\n%maxcore 850\n* xyz 0 1\n'+xyz(s,r['x'])+'*\n'
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        d=Path(tmp)
        (d/'wat.inp').write_text(inp)
        start=cpu()
        res=subprocess.run([shutil.which("orca"),'wat.inp'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=d,timeout=2400)
        log=res.stdout.decode(errors='replace')
        dst.with_suffix('.log.gz').write_bytes(gzip.compress(res.stdout))
        rec=dict(id=r['id'],k=r['k'],cpu=cpu()-start)
        f=[float(v) for v in re.findall(r'^\s*\d+:\s+([-\d.]+) cm\*\*-1',log,re.M)]
        if ('THE OPTIMIZATION HAS CONVERGED' in log and 'ORCA TERMINATED NORMALLY' in log and
            'CPCM Dielectric' in log and len(f)==3*len(s)):
            y=readxyz(d/'wat.xyz',s)
            if connected(S[r['k']],y):
                rec.update(x=y.tolist(),freq=min(sorted(f,key=abs)[6:]),
                    E=float(re.findall(r'FINAL SINGLE POINT ENERGY\s+([-\d.]+)',log)[-1])*627.509474)
        tmpfile=dst.with_suffix('.tmp')
        tmpfile.write_text(json.dumps(rec))
        tmpfile.replace(dst)

def analyze(tasks):
    records=[json.loads((W/f"{r['id']:03}.json").read_text()) for r in tasks]
    output=[]
    for k in S:
        rows=[r for r in records if r['k']==k and r.get('freq',-1)>0]
        zero=min(r['E'] for r in rows)
        for cut in [.2,.25,.3]:
            cluster(k,rows,cut=cut)
            for r in rows:
                t=tasks[r['id']]
                output.append(dict(k=k,cut=cut,cid=r['cid'],rel=r['E']-zero,freq=r['freq'],i=t['i'],arm=t['arm'],job=r['id']))
    pd.DataFrame(records).drop(columns=['x']).to_csv(W/'audit.csv',index=False)
    df=pd.DataFrame(output)
    df.to_csv(W/'classes.csv',index=False)
    for k in S:
        t=df[(df.k==k)&(df.cut==.25)&(df.rel<=3)]
        seen=set(t[t.arm=='mm'].cid)
        both=[(i,r.cid.iloc[0]) for i,r in t[t.arm!='mm'].groupby('i') if len(r)==2 and len(set(r.cid))==1 and r.cid.iloc[0] not in seen]
        print(k,'total, mm, new paired',t.cid.nunique(),len(seen),both)

if __name__=='__main__':
    if sys.argv[1]=='freeze': freeze()
    else:
        for path,h in json.loads((W/'lock.json').read_text()).items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
        tasks=json.loads((W/'jobs.json').read_text())
        if sys.argv[1]=='run':
            with ProcessPoolExecutor(int(sys.argv[2])) as pool:
                for i,_ in enumerate(pool.map(run,tasks),1):
                    if i%10==0: print(i,flush=True)
        analyze(tasks)
