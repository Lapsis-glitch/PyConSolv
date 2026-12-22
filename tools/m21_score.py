"""Prespecified M2 analysis. Refuse to score a partial trial set."""
from m21_run import (ROOT, REF, ARMS, STARTS, SEEDS, WORKERS, LIMIT, jobs, verify,
                    Index, VacuumDiol, write_npz, save, ProcessPoolExecutor, as_completed)
from m15_freeze import validate_minimum
from scipy.stats import t
from pathlib import Path
import numpy as np
import pandas as pd
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

WINDOW = [10000, 20000, 50000, 100000, 200000, 500000, LIMIT]
CACHE = None


def reference():
    global CACHE
    if CACHE is None:
        s = VacuumDiol(8)
        f = json.loads(REF.read_text())
        proper = Index(s.path,len(f['refs']))
        merged = Index(s.path,len(f['refs']),mirror=True)
        for r in f['refs']:
            x = np.array(r['x'])
            proper.add(x)
            if r['merged']==merged.size:
                merged.add(x)
        CACHE = s,f,proper,merged
    return CACHE


def area(costs):
    """Exact normalized log AUC of a right-continuous cumulative count curve."""
    a = np.clip(np.asarray(costs),WINDOW[0],LIMIT)
    return float(np.log(LIMIT/a).sum()/np.log(LIMIT/WINDOW[0]))


def score_one(job):
    start,seed,arm,_ = job
    name = f'{start}-{seed:02d}-{arm}'
    path = ROOT/'scores'/(name+'.json')
    if path.exists():
        return
    s,f,proper,merged = reference()
    with np.load(ROOT/'trials'/(name+'.npz')) as file:
        a = dict(file)
    spent = a['cost']
    assert spent[-1]>=LIMIT and spent[-2]<LIMIT and np.all(np.diff(spent)>0)
    assert np.all(a['gradients']==a['energies'])
    assert np.all(a['residual'][a['reason']=='']<=.001)
    seen, unmerged, near = {}, set(), set()
    new = Index(s.path,len(spent),mirror=True)
    new_proper = Index(s.path,len(spent))
    native_new = Index(s.path,len(spent),mirror=True)
    extras = []
    native_fail = replay_n = replay_match = replay_ok = 0
    native_first = {}
    replay_hits = set()
    # Deterministic 5% sample of unrelaxed proposals, without selecting successes.
    end = int(np.searchsorted(spent,LIMIT,side='right'))
    for i in range(seed%20,end,20):
        r = s.relax(a['y'][i])
        replay_n += 1
        if not r.reason and not a['reason'][i]:
            from PyConSolv.sampling.molecule import distances
            x = a['x'][i][s.path]
            replay_match += int(distances(x,[r.x[s.path]])[0]<=.25)
            replay_ok += 1
        if not r.reason and r.energy<=f['cut']:
            j = merged.find(r.x)
            if j>=0:
                replay_hits.add(j)
    for i in np.flatnonzero((spent<=LIMIT)&(a['reason']=='')&(a['energy']<=f['cut'])):
        x = a['x'][i]
        j = merged.find(x)
        k = proper.find(x)
        if k<0:
            k = proper.size+new_proper.assign(x)
        if j<0:
            who = new.find(x)
            if who<0:
                check = validate_minimum((8,x))
                if check['minimum']<=0 or check['gradient']>.001:
                    continue
                who = new.add(x)
                extras.append(dict(**check,x=x.tolist(),energy=float(a['energy'][i]),attempt=int(i+1)))
            j = merged.size+who
        unmerged.add(k)
        if a['energy'][i]<=f['minimum']+1:
            near.add(j)
        if j not in seen:
            seen[j] = float(spent[i])
            r = s.relax(x)
            if r.reason or r.energy>f['cut']:
                native_fail += 1
                continue
            h = merged.find(r.x)
            if h<0:
                h = merged.size+native_new.assign(r.x)
            native_first.setdefault(h,float(spent[i]))
    times = np.array(list(seen.values()))
    stats = dict(start=start,seed=seed,arm=arm,auc=area(times),proper=len(unmerged),
                 native_auc=area(list(native_first.values())),native_fail=native_fail,
                 near=len(near),extras=len(extras),replay_n=replay_n,replay_ok=replay_ok,
                 replay_match=replay_match,replay_classes=len(replay_hits),
                 attempts=end,failed=int(np.sum(a['reason'][:end]!='')),
                 clashes=int(np.sum(a['reason'][:end]=='clash')),
                 gradients=int(a['gradients'].sum()+a['start_gradients']),
                 accepted_min=float(np.min(a['energy'][:end][a['reason'][:end]==''])),
                 elapsed=float(a['elapsed'][-1]),setup=float(a['setup']),
                 **{k:float(a[k].sum()) for k in ['selection_s','proposal_s','relax_s','identity_s']},
                 **{f'b{b}':int(np.sum(times<=b)) for b in WINDOW})
    save(path,dict(summary=stats,discoveries=seen,extras=extras))


def interval(x):
    x = np.asarray(x)
    mean = x.mean()
    half = t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return np.array([mean,mean-half,mean+half])


def decision(df, metric='auc'):
    rows = []
    gates = []
    wide = df.pivot(index=['seed','start'],columns='arm',values=metric)
    if not np.all(np.isfinite(wide) & (wide>0)):
        raise ValueError('zero or missing AUC')
    for a,b in [('archive','energy'),('energy','uniform'),('archive','uniform')]:
        logs = np.log(wide[a]/wide[b])
        ratio,lo,hi = np.exp(interval(logs.groupby(level='seed').mean()))
        rows.append(dict(contrast=a+'/'+b,ratio=ratio,lo=lo,hi=hi,
                         starts=np.exp(logs.groupby(level='start').mean()).to_dict()))
    pairs = df.pivot(index=['seed','start'],columns='arm',values='b20000')
    for a,b in [('archive','energy'),('energy','archive')]:
        delta = pairs[a]-.9*pairs[b]
        for group,x in [('pooled',delta.groupby(level='seed').mean()),
                        ('trans',delta.xs('trans',level='start'))]:
            point,lo,hi = interval(x)
            gates.append(dict(arm=a,group=group,delta=point,lo=lo,hi=hi,passed=bool(lo>0)))
    r = rows[0]
    passed = (r['lo']>1 and r['ratio']>=1.05 and min(r['starts'].values())>=1
              and all(g['passed'] for g in gates[:2]))
    verdict = 'KEEP_ARCHIVE' if passed else 'PREFER_ENERGY_AUC' if r['hi']<1.05 else 'INCONCLUSIVE'
    return dict(verdict=verdict,comparisons=rows,guardrails=gates)


def summarize():
    objects = [json.loads(p.read_text()) for p in sorted((ROOT/'scores').glob('*.json'))]
    df = pd.DataFrame([x['summary'] for x in objects])
    assert len(df)==450 and not df.duplicated(['arm','start','seed']).any()
    df.to_csv(ROOT/'trials.csv',index=False)
    for groups,name in [(['arm'],'means'),(['start','arm'],'by_start')]:
        df.groupby(groups).mean(numeric_only=True).to_csv(ROOT/(name+'.csv'))
    save(ROOT/'decision.json',decision(df))
    save(ROOT/'native.json',decision(df,'native_auc'))
    s,f,_,merged = reference()
    novel = Index(s.path, max(1,sum(len(o['extras']) for o in objects)), mirror=True)
    records = []
    for o in objects:
        for r in o['extras']:
            j = novel.assign(np.array(r['x']))
            if j==len(records):
                records.append(r)
    save(ROOT/'additional.json',records)
    fig,axes = plt.subplots(1,2,figsize=(11,4.2))
    for arm in ARMS:
        b = df[df.arm==arm]
        axes[0].plot(WINDOW,[b[f'b{x}'].mean() for x in WINDOW],'.-',label=arm)
        axes[1].plot(STARTS,b.groupby('start').auc.mean().reindex(STARTS),'.-',label=arm)
    axes[0].set(xscale='log',xlabel='Charged gradient equivalents',ylabel='Distinct classes')
    axes[1].set(ylabel='Normalized log-budget AUC',xlabel='Supplied start')
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT/'discovery.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    verify()
    tasks = jobs()
    if not all((ROOT/'trials'/f'{p}-{i:02d}-{a}.npz').exists() for p,i,a,_ in tasks):
        raise SystemExit('all 450 runs required')
    (ROOT/'scores').mkdir(exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        for i,future in enumerate(as_completed([pool.submit(score_one,j) for j in tasks]),1):
            future.result()
            if i%50==0:
                print(i,'scored',flush=True)
    summarize()
