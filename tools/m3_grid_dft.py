"""Post hoc ORCA check of matched grid hits. Oracle choice, not a practical selection rule."""
from m3_methods import ROOT,S,shape,same
from m3_water import W
from PyConSolv.ensemble import backends,Options
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tempfile
import json
import pandas as pd
import gzip

def check(task):
    k,i,tag,ref,zero=task
    record=json.loads((ROOT/'grid-check'/k/'records'/f'{tag}.json').read_text())
    folder=ROOT/'grid-orca'
    dest=folder/f'{k}-{i}.json'
    if dest.exists():
        return json.loads(dest.read_text())
    symbols=S[k]['symbols']
    info=backends.describe('orca',Options(solvent='water'),symbols)
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        try:
            result=backends.optimize(d,info,symbols,record['x'],2400)
        finally:
            dest.with_suffix('.log.gz').write_bytes(gzip.compress((d/'output.log').read_bytes()))
    target=json.loads((W/f'{ref:03}.json').read_text())
    p=S[k]['path']
    result.update(k=k,i=i,tag=tag,rel=result['energy']-zero,
                  match=abs(result['energy']-target['E'])<=.1 and same(shape(result['x'],p),shape(target['x'],p),k!='ME'))
    dest.write_text(json.dumps(result))
    return result

if __name__=='__main__':
    grid=pd.read_csv(ROOT/'grid-check.csv')
    classes=pd.read_csv(W/'classes.csv').query('cut==.25')
    tasks=[]
    for k,t in classes.groupby('k'):
        mm=set(t[t.arm=='mm'].cid)
        r=t.loc[t.rel.idxmin()]
        zero=json.loads((W/f'{r.job:03}.json').read_text())['E']
        for i,pair in t[(t.arm!='mm')&(t.rel<=3)].groupby('i'):
            if len(pair)==2 and pair.cid.nunique()==1 and pair.cid.iloc[0] not in mm:
                tag=grid[(grid.k==k)&(grid.i==i)].iloc[0]['first']
                if pd.notna(tag):
                    tasks.append((k,int(i),tag,int(pair.job.iloc[0]),zero))
    (ROOT/'grid-orca').mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        out=pd.DataFrame(pool.map(check,tasks)).drop(columns=['x'])
    out.to_csv(ROOT/'grid-orca.csv',index=False)
    print(out.to_string(index=False))
