"""Post-run independent step integration, raw cost reconciliation and diagnostics."""
from pathlib import Path
import math
import json
import hashlib
from statistics import mean, stdev
import numpy as np
import pandas as pd
from scipy.stats import t

root=Path('runs/m2')
lock=json.loads((root/'lock.json').read_text())
for path,expected in lock['sha256'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected
expected=json.loads((root/'decision.json').read_text())
auc={}
rows=[]
for path in sorted((root/'scores').glob('*.json')):
    obj=json.loads(path.read_text())
    row=obj['summary']
    times=sorted(obj['discoveries'].values())
    assert len(times)==row['b1000000']
    edges=[10000]+[v for v in times if v>10000]+[1000000]
    val=math.fsum(sum(v<=a for v in times)*math.log10(b/a) for a,b in zip(edges,edges[1:]))/2
    assert abs(val-row['auc'])<1e-8
    auc[row['seed'],row['start'],row['arm']]=val
    with np.load(root/'trials'/(path.stem+'.npz')) as file:
        reason=file['reason']
        cost=file['cost']
        checks=np.where(reason=='',2,1)
        assert not set(reason)-{'','clash','iterations','optimizer','bond'}
        assert np.allclose(cost,file['start_cost']+np.cumsum(file['gradients']+checks*1.1994496031600403),atol=1e-5,rtol=0)
        assert len(cost)-1==row['attempts'] and cost[-2]<1e6<cost[-1]
        assert file['gradients'].sum()+file['start_gradients']==row['gradients']
        assert np.isin(times,cost).all()
        assert (file['residual'][reason=='']<=1e-3).all()
        rows.append(dict(start=row['start'],seed=row['seed'],arm=row['arm'],auc=val,
                         crosses=float(cost[-1]-1e6),restart_rate=float((file['parent'][:-1]<0).mean()),
                         parent_count=int(len(set(file['parent'][:-1]) - {-1})),
                         max_residual=float(file['residual'][reason==''].max())))
assert len(auc)==400
pd.DataFrame(rows).to_csv(root/'audit.csv',index=False)
for item in expected['comparisons']:
    control=item['control']
    vals=[[math.log(auc[i,p,'archive']/auc[i,p,control]) for p in lock['starts']] for i in lock['seeds']]
    m=list(map(mean,vals))
    width=t.ppf(.975,19)*stdev(m)/math.sqrt(20)
    ci=[math.exp(mean(m)+a*width) for a in [-1,0,1]]
    assert np.allclose(ci,[item[k] for k in ['lo','ratio','hi']])
    print(control,ci,'without embed2',math.exp(mean(mean(v[:2]+v[3:]) for v in vals)))
print(pd.DataFrame(rows).groupby('arm')[['parent_count','restart_rate','max_residual']].mean())
print('400 scores and raw budgets verified')
