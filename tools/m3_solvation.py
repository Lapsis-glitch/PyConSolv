"""Secondary vertical continuum solvent shifts at the same DFT geometry."""
import time, json, re, tempfile, subprocess, shutil, gzip, sys
from m3_methods import ROOT,S,xyz,cpu,Path,ProcessPoolExecutor,jobs

def single(task):
    k,i,solvent=task
    r=json.loads((ROOT/'dft'/k/f'mm-{i:03}.json').read_text())
    path=ROOT/'cpcm'/k/f'{solvent}-{i:03}.json'
    if 'E' not in r or r['freq']<=0 or path.exists(): return
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir='/tmp') as folder:
        d=Path(folder)
        inp=f'! r2SCAN-3c TightSCF CPCM({solvent})\n%maxcore 900\n* xyz 0 1\n'+xyz(S[k]['symbols'],r['x'])+'*\n'
        (d/'sp.inp').write_text(inp)
        begin=cpu()
        res=subprocess.run([shutil.which('orca'),'sp.inp'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                           cwd=d,timeout=600)
        out=res.stdout.decode(errors='replace')
        row=dict(k=k,i=i,solvent=solvent,cpu=cpu()-begin)
        path.with_suffix('.log.gz').write_bytes(gzip.compress(res.stdout))
        if res.returncode or 'ORCA TERMINATED NORMALLY' not in out or 'CPCM Dielectric' not in out:
            raise RuntimeError(str(path))
        row['E']=float(re.findall(r'FINAL SINGLE POINT ENERGY\s+([-\d.]+)',out)[-1])*627.509474
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(row))
        tmp.replace(path)

if __name__=='__main__':
    todo={(k,i) for k,i,_,_ in jobs('dft')}
    end=time.monotonic()+5400
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        while todo:
            ready=[(k,i) for k,i in sorted(todo) if (ROOT/'dft'/k/f'mm-{i:03}.json').exists()]
            if ready:
                list(pool.map(single,[(k,i,s) for k,i in ready for s in ('water','chloroform')]))
                todo.difference_update(ready)
                print(len(todo),'sources outstanding',flush=True)
            elif time.monotonic()>end: raise TimeoutError('missing DFT jobs')
            else: time.sleep(10)
