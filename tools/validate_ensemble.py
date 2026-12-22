"""Small fixed engineering panel. Aggregate only after all configured runs finish."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd
from PyConSolv.ensemble import Options, run
from PyConSolv.ensemble.search import load_molecule, grouped
from PyConSolv.ensemble.identity import Identity
from PyConSolv.ensemble.backends import digest

PANEL={"aminopropanol":"NCCCO","ethyl_acetate":"CCOC(=O)C","hydroxyamide":"CC(=O)NCCO",
       "methoxypropane":"CCCOC","phenethyl_alcohol":"OCCc1ccccc1",
       "butylamine":"CCCCN","methyl_thioether":"CCCSC","cyclohexanol":"OC1CCCCC1"}
ARMS={"energy":("energy",8,0),"rescue":("energy",6,2),"uniform":("uniform",8,0),"etkdg":("etkdg",8,0)}
SEEDS=[78415,220488,975131]
OUT=Path("runs/ensemble-validation")


def config(job):
    name,seed,arm=job
    policy,limit,rescue=ARMS[arm]
    return Options(smiles=PANEL[name],seed=seed,attempts=48,refine="gfn2",solvent="water",
                   limit=limit,rescue=rescue,policy=policy,frequencies=True)


def trial(job):
    name,seed,arm=job
    folder=OUT/name/f"{seed}-{arm}"
    t=time.perf_counter()
    summary=run(folder,config(job))
    status=summary['stages'][-1]
    result=dict(name=name,seed=seed,arm=arm,seconds=time.perf_counter()-t,
                mm=summary['stages'][0]['distinct'],attempted=status['attempts'],
                accepted=status['accepted'],distinct=status['distinct'],rescue_exclusive=status['rescue_exclusive'])
    if not (folder/'elapsed.json').exists():
        (folder/'elapsed.json').write_text(json.dumps(result))
    return json.loads((folder/'elapsed.json').read_text())


def score(rows):
    for name in PANEL:
        sub=[r for r in rows if r['name']==name]
        entries=[]
        for r in sub:
            path=OUT/name/f"{r['seed']}-{r['arm']}"
            for item in json.loads((path/'gfn2.json').read_text()):
                item['id']=path.name+'/'+item['id']
                entries.append(item)
        identity=Identity(load_molecule(Options(smiles=PANEL[name])))
        groups=grouped(entries,identity)
        target=[g for g in groups if g['energy']<=groups[0]['energy']+3]
        for r in sub:
            tag=f"{r['seed']}-{r['arm']}/"
            r['known']=len(target)
            r['hits']=sum(any(i.startswith(tag) for i in g['members']) for g in target)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'trials.csv',index=False)
    print(df.groupby('arm').sum(numeric_only=True).to_string())
    print(df.groupby(['name','arm']).hits.mean().unstack().round(2).to_string())


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    jobs=list(product(PANEL,SEEDS,ARMS))
    np.random.default_rng(11735).shuffle(jobs)
    lock=dict(driver=digest(__file__),jobs=[asdict(config(j)) for j in jobs],
              code={p.name:digest(p) for p in Path("src/PyConSolv/ensemble").glob("*.py")})
    path=OUT/'plan.json'
    if path.exists():
        assert json.loads(path.read_text())==lock
    else:
        path.write_text(json.dumps(lock,indent=2))
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        data=[]
        for i,row in enumerate(pool.map(trial,jobs),1):
            data.append(row)
            if i%10==0: print(i,'finished',flush=True)
    score(data)
