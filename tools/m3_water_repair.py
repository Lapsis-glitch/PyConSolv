"""Sensitivity only. Keep the 119 original records unchanged."""
import json,re,gzip
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import m3_water as base
from m3_methods import shape,same,S

W=base.W
extra=W/'supplement'
def rerun(r):
    base.W=extra
    base.run(r)

if __name__=='__main__':
    extra.mkdir(exist_ok=True)
    records=json.loads((W/'jobs.json').read_text())
    tasks=[]
    for j in [56,75,79]:
        original=json.loads((W/f'{j:03}.json').read_text())
        text=gzip.decompress((W/f'{j:03}.log.gz').read_bytes()).decode()
        if 'freq' not in original:
            assert j==75 and 'GEOMETRY OPTIMIZATION CYCLE  50' in text
            section=text.rsplit('CARTESIAN COORDINATES (ANGSTROEM)',1)[1].strip().splitlines()[1:17]
            assert [l.split()[0] for l in section]==S['BD']['symbols']
            x=np.array([l.split()[1:] for l in section],float)
            offsets=[x]
        else:
            assert original['freq']<0
            x=np.array(original['x'])
            lines=re.split(r'^\s*6\s+7\s+8\s+9\s+10\s+11\s*$',text.split('NORMAL MODES')[-1],flags=re.M)[1].strip().splitlines()
            u=np.array([float(l.split()[1]) for l in lines[:x.size]]).reshape(x.shape)
            offsets=[x+sign*.2*u/np.linalg.norm(u,axis=1).max() for sign in (-1,1)]
        for idx,y in enumerate(offsets):
            tasks.append(dict(id=j*10+idx,k='BD',x=y.tolist()))
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(rerun,tasks))
    valid=[json.loads(p.read_text()) for p in W.glob('[0-9]*.json')]
    valid=[r for r in valid if r['k']=='BD' and r.get('freq',-1)>0]
    zero=min(r['E'] for r in valid)
    p=S['BD']['path']
    for task in tasks:
        r=json.loads((extra/f"{task['id']}.json").read_text())
        if r.get('freq',-1)<=0:
            print(task['id'],'rejected',r.get('freq'))
            continue
        hits=[q['id'] for q in valid if abs(r['E']-q['E'])<.1 and same(shape(r['x'],p),shape(q['x'],p))]
        print(task['id'],records[task['id']//10]['arm'],r['freq'],round(r['E']-zero,4),hits)
