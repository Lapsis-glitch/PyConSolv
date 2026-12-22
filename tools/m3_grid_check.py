"""Operational check of the shipped grid on GFN2 ALPB water pilot targets."""
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from PyConSolv.ensemble import run,Options
from m3_methods import ROOT,S,shape,same
from m3_panel import MOLS


def trial(k):
    root=ROOT/'grid-check'/k
    n=len(S[k]['path'])-3
    opts=Options(smiles=MOLS[k],seed=78217,attempts=8,limit=1,refine='gfn2',solvent='water',
                 direct_grid=3**n,frequencies=True,merge_mirrors=True,workers=(5 if k=='BD' else 1))
    summary=run(root,opts)
    targets=pd.read_csv(ROOT/'confirmation.csv').query("method=='water' and k==@k")
    records=[json.loads(path.read_text()) for path in (root/'records').glob('gfn2-*.json')]
    grid=[r for r in records if r['parent'].startswith('grid-')]
    assert len(grid)==3**n
    p=S[k]['path']
    result=[]
    for row in targets.itertuples():
        t=json.loads((ROOT/'water'/k/f'raw-{row.i:03}.json').read_text())
        y=shape(t['x'],p)
        matches=[r for r in grid if 'energy' in r and abs(r['energy']-t['E'])<.1
                 and same(shape(r['x'],p),y,k!='ME')]
        result.append(dict(k=k,i=row.i,attempts=len(grid),accepted=sum('energy' in r for r in grid),
                     matches=len(matches),first=next((r['id'] for r in sorted(matches,key=lambda b:b['id'])),None)))
    return result

if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        out=pd.DataFrame([r for group in pool.map(trial,S) for r in group])
    print(out.to_string(index=False))
    out.to_csv(ROOT/'grid-check.csv',index=False)
