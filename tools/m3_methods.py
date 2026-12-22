"""M3 exploratory paired transfer pilot. Run from the checkout root."""
import json, os, re, time, tempfile, subprocess, shutil, resource, sys, gzip
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT=Path("runs/m3").absolute()
S=json.loads((ROOT/'panel.json').read_text())
GX=str(ROOT/'gx/bin/xtb')
METHODS=dict(vac=[],water=['--alpb','water'],chloroform=['--alpb','chcl3'])
def xyz(s,x):
    return ''.join(f"{a} {b:.12f} {c:.12f} {d:.12f}\n" for a,(b,c,d) in zip(s,x))

def readxyz(path,s):
    data=[l.split() for l in path.read_text().splitlines()[2:2+len(s)]]
    assert [l[0] for l in data]==s
    return np.array([l[1:4] for l in data],float)

def shape(x,p):
    y=np.asarray(x)[p]
    return y-y.mean(axis=0)

def same(a,b,reverse=True,cut=.25):
    # Orthogonal Procrustes with reflections, and path reversal for symmetric chains.
    for y in ([b,b[::-1]] if reverse else [b]):
        u,_,v=np.linalg.svd(a.T@y)
        fit=a@u@v
        if np.mean(np.sum((fit-y)**2,axis=1))>cut**2: continue
        def normals(x):
            d=np.diff(x,axis=0)
            z=np.cross(d[:-1],d[1:])
            return z/np.linalg.norm(z,axis=1)[:,None],d[1:-1]/np.linalg.norm(d[1:-1],axis=1)[:,None]
        def angles(x):
            z,axis=normals(x)
            return np.arctan2(np.sum(np.cross(z[:-1],z[1:])*axis,axis=1),np.sum(z[:-1]*z[1:],axis=1))
        if np.min(np.cos(angles(fit)-angles(y)))>=np.cos(np.deg2rad(40)): return True
    return False

def cluster(k,rows,field='x',cut=.25):
    p=S[k]['path']
    reps=[]
    for r in sorted(rows,key=lambda a:a['E']):
        a=shape(r[field],p)
        for j,(e,b) in enumerate(reps):
            if r['E']-e<=.1 and same(a,b,k!='ME',cut): break
        else:
            j=len(reps)
            reps.append((r['E'],a))
        r['cid']=j
    return len(reps)

def sources(k):
    rows=S[k]['rows']
    cluster(k,rows,'mm')
    return sorted([min((r for r in rows if r['cid']==j),key=lambda r:r['E']) for j in set(r['cid'] for r in rows)],key=lambda r:r['cid'])

def connected(m,x):
    i,j=np.triu_indices(len(x),1)
    d=np.linalg.norm(x[i]-x[j],axis=1)
    rad=np.array([{'H':.31,'C':.76,'O':.66}[s] for s in m['symbols']])
    bonds={tuple(sorted(b)) for b in m['bonds']}
    return set(zip(i[d<1.24*(rad[i]+rad[j])],j[d<1.24*(rad[i]+rad[j])]))==bonds

def cpu():
    t=resource.getrusage(resource.RUSAGE_CHILDREN)
    return t.ru_utime+t.ru_stime+time.process_time()

def jobargs(method):
    if method=='gx': return [GX,'start.xyz','--gxtb','--ohess','vtight']
    if method=='dft': return [shutil.which("orca"),'start.inp']
    return [shutil.which('xtb'),'start.xyz','--gfn','2','--ohess','vtight',*METHODS[method]]

calc=None
def run(job):
    global calc
    k,i,arm,method=job
    m=S[k]
    r=m['rows'][i]
    x=np.array(r[arm.split('_')[0]])
    if arm.endswith('_j'):
        x+=np.random.default_rng([394817,i]).normal(0,.01,x.shape)
    dest=ROOT/method/k/f"{arm}-{i:03}.json"
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.exists(): return
    symbols=m['symbols']
    if method=='mace' and calc is None:
        from mace.calculators import MACECalculator
        calc=MACECalculator(model_paths=str(Path.home()/'.cache/mace/MACE-OFF23_small.model'),
                            device='cpu',default_dtype='float64')
    result=dict(k=k,i=i,arm=arm,method=method,kind=r['kind'])
    out=''
    with tempfile.TemporaryDirectory(dir='/tmp') as folder:
        d=Path(folder)
        t0=time.perf_counter()
        c0=cpu()
        try:
            if method=='mace':
                from ase import Atoms
                from ase.optimize import BFGS
                a=Atoms(symbols,positions=x,calculator=calc)
                opt=BFGS(a,logfile=None)
                if not opt.run(fmax=.003,steps=400): raise ValueError('MACE optimization failed')
                y=a.positions
                E=a.get_potential_energy()*23.060548
                result.update(steps=int(opt.nsteps),force=float(np.linalg.norm(a.get_forces(),axis=1).max()))
            else:
                coord=xyz(symbols,x)
                (d/'start.xyz').write_text(f'{len(x)}\n\n'+coord)
                if method=='dft':
                    (d/'start.inp').write_text('! r2SCAN-3c TightSCF TightOpt Freq\n%maxcore 900\n* xyz 0 1\n'+coord+'*\n')
                cmd=jobargs(method)
                proc=subprocess.run(cmd,cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=1800)
                out=proc.stdout.decode(errors='replace')
                if proc.returncode: raise ValueError('exit '+str(proc.returncode))
                if method=='dft':
                    if 'THE OPTIMIZATION HAS CONVERGED' not in out or 'ORCA TERMINATED NORMALLY' not in out: raise ValueError('ORCA convergence')
                    y=readxyz(d/'start.xyz',symbols)
                    E=float(re.findall(r'FINAL SINGLE POINT ENERGY\s+([-\d.]+)',out)[-1])*627.509474
                    freq=[float(f) for f in re.findall(r'^\s*\d+:\s+([-\d.]+) cm\*\*-1',out,re.M)]
                    result['steps']=out.count('GEOMETRY OPTIMIZATION CYCLE')
                else:
                    if 'GEOMETRY OPTIMIZATION CONVERGED' not in out or 'normal termination of xtb' not in out: raise ValueError('xtb convergence')
                    y=readxyz(d/'xtbopt.xyz',symbols)
                    header=(d/'xtbopt.xyz').read_text().splitlines()[1].split()
                    E=float(header[1])*627.509474
                    freq=[float(l.split()[-3]) for l in (d/'vibspectrum').read_text().splitlines() if l.strip() and l.split()[0].isdigit()]
                    result.update(steps=int(re.search(r'CONVERGED AFTER\s+(\d+)',out)[1]),gnorm=float(header[3]))
                if len(freq)!=3*len(x): raise ValueError('frequency count '+str(len(freq)))
                result.update(freq=min(sorted(freq,key=abs)[6:]),modes=freq)
            if not connected(m,y): raise ValueError('connectivity')
            if not np.isfinite(E): raise ValueError('energy')
            result.update(E=float(E),x=y.tolist())
        except Exception as exc:
            result.update(error=str(exc))
        result.update(cpu=cpu()-c0,wall=time.perf_counter()-t0)
        if out and (method=='dft' or 'error' in result or i==0):
            dest.with_suffix('.log.gz').write_bytes(gzip.compress(out.encode()))
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,allow_nan=False))
    tmp.replace(dest)

def jobs(method):
    for k,m in S.items():
        if method in METHODS:
            for r in m['rows']:
                for arm in ['raw','mm']:
                    yield k,r['i'],arm,method
                    if r['i']%10==0: yield k,r['i'],arm+'_j',method
        else:
            for r in sources(k):
                yield k,r['i'],'mm',method

if __name__=='__main__':
    tasks=[j for method in sys.argv[2:] for j in jobs(method)]
    np.random.default_rng(53591).shuffle(tasks)
    print(len(tasks),'jobs',flush=True)
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for i,_ in enumerate(pool.map(run,tasks),1):
            if i%100==0 or i==len(tasks): print(i,flush=True)
