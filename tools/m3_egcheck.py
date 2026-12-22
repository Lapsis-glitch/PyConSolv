"""Reoptimize the EG panel plus both rescue endpoints with finer DFT quadrature."""
import json,re,gzip,tempfile,shutil,subprocess
from m3_methods import ROOT,S,xyz,readxyz,cluster,ProcessPoolExecutor,Path,connected,cpu

def check(p):
    original=json.loads(p.read_text())
    out=ROOT/'egcheck'/p.name
    if out.exists(): return json.loads(out.read_text())
    s=S['EG']['symbols']
    inp='! r2SCAN-3c DEFGRID3 VeryTightSCF VeryTightOpt Freq\n%maxcore 1000\n* xyz 0 1\n'+xyz(s,original['x'])+'*\n'
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        d=Path(tmp)
        (d/'eg.inp').write_text(inp)
        start=cpu()
        res=subprocess.run([shutil.which("orca"),'eg.inp'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=d,timeout=1200)
        log=res.stdout.decode(errors='replace')
        out.with_suffix('.log.gz').write_bytes(gzip.compress(res.stdout))
        assert 'THE OPTIMIZATION HAS CONVERGED' in log and 'ORCA TERMINATED NORMALLY' in log
        f=[float(v) for v in re.findall(r'^\s*\d+:\s+([-\d.]+) cm\*\*-1',log,re.M)]
        assert len(f)==3*len(s)
        y=readxyz(d/'eg.xyz',s)
        assert connected(S['EG'],y)
        r=dict(source=p.stem,x=y.tolist(),cpu=cpu()-start,freq=min(sorted(f,key=abs)[6:]),
               E=float(re.findall(r'FINAL SINGLE POINT ENERGY\s+([-\d.]+)',log)[-1])*627.509474)
        out.write_text(json.dumps(r))
        return r

if __name__=='__main__':
    (ROOT/'egcheck').mkdir(exist_ok=True)
    with ProcessPoolExecutor(10) as pool:
        rows=list(pool.map(check,sorted((ROOT/'dft/EG').glob('*.json'))))
    cluster('EG',rows)
    for r in rows:
        print(r['source'],r['cid'],round(r['E']-min(x['E'] for x in rows),4),r['freq'])
