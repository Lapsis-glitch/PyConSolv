"""Exploratory reproducibility check. Perturb one starting proposal per exclusive class."""
import numpy as np
from m3_methods import ROOT, S, run, same, shape, ProcessPoolExecutor
from m3_analyze import ok
import json
import pandas as pd

def check(row):
    method,k,i=row['method'],row['k'],row['i']
    p=S[k]['path']
    def fetch(arm):
        return json.loads((ROOT/method/k/f"{arm}-{i:03}.json").read_text())
    target=fetch(row['only'])
    for a in ('raw','mm'):
        # Same perturbation as the prespecified 10% check, reuse the job if present.
        run((k,i,a+'_j',method))
        test=fetch(a+'_j')
        row[a+'_repeat']=bool(ok(test) and abs(test['E']-target['E'])<=.1 and
                             same(shape(test['x'],p),shape(target['x'],p),k!='ME'))
    row['persistent']=row[row['only']+'_repeat'] and not row[('raw' if row['only']=='mm' else 'mm')+'_repeat']
    return row

if __name__=='__main__':
    rows=pd.read_csv(ROOT/'unique.csv').to_dict('records')
    with ProcessPoolExecutor(10) as pool:
        out=pd.DataFrame(pool.map(check,rows))
    out.to_csv(ROOT/'confirmation.csv',index=False)
    print(out.groupby(['k','method','only']).persistent.agg(['sum','size']))
