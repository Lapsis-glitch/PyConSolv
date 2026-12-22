"""One-step discovery yields. All reference comparisons are offline."""
from m15_screen import ARMS, SEEDS, BUDGETS, ROOT, VacuumDiol
from m15_freeze import Index, validate_minimum
from PyConSolv.sampling.molecule import TARGETS, wrap
from benchmark_sampling import save
from rdkit import Chem
from itertools import combinations
from time import perf_counter as clock
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def bins(s,x):
    return np.argmin(abs(wrap(s.angles(x)[:,None]-TARGETS)), axis=1)


def records(n):
    frozen = load(f'c{n}_frozen')
    refs = frozen['refs']
    s = VacuumDiol(n)
    panel = load('screen')[f'c{n}']['panel']
    parent_bins = {p:bins(s,np.array(refs[p]['x'])) for p in panel}
    cal = load(f'c{n}_calibration')
    proper = Index(s.path,len(refs))
    merged = Index(s.path,len(refs),mirror=True)
    for r in refs:
        x = np.array(r['x'])
        assert proper.add(x)==r['proper']
        if r['merged']==merged.size:
            merged.add(x)
    rows, novel = [], []
    missing = Index(s.path, 200*len(panel)*3,mirror=True)
    for seed in SEEDS:
        for arm in ARMS:
            attempt = 0
            for path in sorted((ROOT/'screen').glob(f'c{n}-{seed}-{arm}-*.npz')):
                with np.load(path) as a:
                    block = dict(a)
                for i,x in enumerate(block['x']):
                    p = int(block['parent'][i])
                    attempt += 1
                    r = {k:block[k][i] for k in ('initial','energy','residual','energies','gradients','iterations','reason')}
                    cost = r['gradients']+(r['energies']-r['gradients'])*cal['energy_equiv']
                    # One screen before optimization and one after a successful relaxation.
                    cost += (1+int(not r['reason']))*cal['check_equiv']
                    r.update(n=n,seed=seed,arm=arm,attempt=attempt,parent=p,charged=cost,
                             parent_merged=refs[p]['merged'],parent_delta=refs[p]['delta'],
                             proposal_s=block['timing'][i,0],relax_s=block['timing'][i,1],
                             proper=-1,merged=-1,novel=-1,low=False)
                    if not r['reason']:
                        changes = parent_bins[p]!=bins(s,x)
                        r.update(hamming=int(sum(changes)),backbone=int(sum(changes[1:-1])),
                                 hydroxyl=int(changes[0])+int(changes[-1]))
                        if r['energy']<=frozen['cut']:
                            before = clock()
                            r.update(low=True,merged=merged.find(x),proper=proper.find(x))
                            r['match_s'] = clock()-before
                            if r['merged']<0:
                                j = missing.assign(x)
                                r['novel'] = j
                                if j==len(novel):
                                    novel.append(dict(n=n,novel=j,x=x.tolist(),energy=r['energy'],
                                                      **validate_minimum((n,x))))
                    rows.append(r)
            if attempt!=10*len(panel):
                raise ValueError(f'incomplete trial {n} {arm} {seed} {attempt}')
    save(ROOT/f'c{n}_novel.json',novel)
    print('outside',n,len(novel),flush=True)
    return pd.DataFrame(rows)


def summarize(block, ref):
    found = block[block.merged>=0]
    unique = set(found.merged)
    proper = set(found.loc[found.proper>=0,'proper'])
    near = set(ref.loc[ref.delta<=1,'merged'])
    rare = set(ref.loc[~ref.merged_sources.str.contains('grid'),'merged'])
    return dict(unique=len(unique),recall=len(unique)/ref.merged.nunique(),
                proper_recall=len(proper)/len(ref),near_recall=len(unique&near)/len(near),
                offgrid=len(unique&rare),offgrid_recall=len(unique&rare)/len(rare),
                novel=block.loc[block.novel>=0,'novel'].nunique(),attempts=len(block),
                gradients=block.gradients.sum(),charged=block.charged.sum(),
                duplicate=1-len(unique)/max(len(found),1),hits=len(found),
                hamming=block.hamming.mean(),returns=(found.merged==found.parent_merged).sum(),
                failed=(block.reason!='').sum())


def parents(n,df,ref):
    a = df[df.arm=='oracle']
    sets = {}
    stats = []
    for p,b in a.groupby('parent'):
        assert len(b)==200
        code = ref.loc[p,'merged']
        hits = b[b.merged>=0]
        dest = set(hits.merged)-{code}
        sets[p] = dest
        row = dict(n=n,parent=p,parent_merged=code,delta=ref.loc[p,'delta'],oo=ref.loc[p,'oo'],
                   sources=ref.loc[p,'merged_sources'],destinations=len(dest),
                   returns=(hits.merged==code).sum()/len(b),low=len(hits)/len(b),
                   gradient_yield=1e5*len(dest)/b.gradients.sum(),hamming=b.hamming.mean())
        for key,part in [('first',b[b.seed<9310]),('second',b[b.seed>=9310])]:
            ids = set(part.loc[part.merged>=0,'merged'])-{code}
            row[key] = 1e5*len(ids)/part.gradients.sum()
        stats.append(row)
    summary = pd.DataFrame(stats).set_index('parent')
    for p in sets:
        others = set().union(*(v for k,v in sets.items() if k!=p))
        summary.loc[p,'exclusive'] = len(sets[p]-others)
    summary.to_csv(ROOT/f'c{n}_parents.csv')
    overlap = pd.DataFrame([dict(a=i,b=j,common=len(sets[i]&sets[j]),
                                jaccard=len(sets[i]&sets[j])/max(1,len(sets[i]|sets[j])))
                            for i,j in combinations(sets,2)])
    overlap.to_csv(ROOT/f'c{n}_overlap.csv',index=False)
    hits = a[a.merged>=0].groupby(['parent','merged']).size().unstack(fill_value=0)
    hits.reindex(index=summary.index,columns=range(ref.merged.nunique()),fill_value=0).to_csv(ROOT/f'c{n}_matrix.csv')
    print(n,'parent yield',summary.gradient_yield.agg(['min','median','max']).to_dict(),
          'split rho',spearmanr(summary['first'],summary.second).statistic,
          'energy rho',spearmanr(summary.delta,summary.gradient_yield).statistic,
          'median Jaccard',overlap.jaccard.median(),flush=True)
    return summary


def analyze():
    all_scores, pooled, contrasts = [],[],[]
    fig,axes = plt.subplots(2,2,figsize=(11,7))
    for line,n in zip(axes,(4,8)):
        df = records(n)
        ref = pd.read_csv(ROOT/f'c{n}_reference.csv')
        df.to_csv(ROOT/f'c{n}_attempts.csv',index=False)
        df.groupby(['arm','reason']).size().to_csv(ROOT/f'c{n}_failures.csv')
        df.groupby(['arm','hamming']).size().to_csv(ROOT/f'c{n}_hamming.csv')
        df[df.merged>=0].groupby(['arm','merged']).size().to_csv(ROOT/f'c{n}_hits.csv')
        table = parents(n,df,ref)
        ax,scatter = line
        for arm,group in df.groupby('arm'):
            pooled.append(dict(n=n,arm=arm,**summarize(group,ref)))
            curves = []
            for seed,b in group.groupby('seed'):
                for axis in ['gradients','charged']:
                    spent = b[axis].cumsum()
                    for budget in BUDGETS:
                        if spent.iloc[-1]>=budget:
                            part = b[spent<=budget]
                            all_scores.append(dict(n=n,arm=arm,seed=seed,axis=axis,budget=budget,**summarize(part,ref)))
                first = b[(b.merged>=0)&~b.merged.duplicated()].index
                g = b.gradients.cumsum()
                budgets = np.arange(0,40001,500)
                curves.append(np.where(budgets<=g.iloc[-1],np.searchsorted(g.loc[first],budgets,side='right'),np.nan))
            y = np.array(curves)
            ok = np.isfinite(y).all(axis=0)
            ax.plot(budgets[ok],y[:,ok].mean(0),label=arm)
        ax.set(xlabel='Cumulative gradient calls',ylabel=f'C{n} distinct merged minima')
        ax.legend()
        scatter.scatter(table.delta,table.gradient_yield,c=table.oo,cmap='viridis')
        scatter.set(xlabel='Parent energy above minimum (kcal/mol)',ylabel=f'C{n} new classes / 100k gradients')
    fig.tight_layout()
    fig.savefig(ROOT/'screen.png',dpi=150)
    plt.close(fig)
    pd.DataFrame(pooled).to_csv(ROOT/'pooled.csv',index=False)
    d = pd.DataFrame(all_scores)
    d.to_csv(ROOT/'by_seed.csv',index=False)
    for key,b in d.groupby(['n','axis','budget']):
        wide = b.pivot(index='seed',columns='arm',values='unique')
        if len(wide)!=len(SEEDS) or wide.isna().any().any():
            continue
        for control in ['fixed','restart']:
            diff = wide.oracle-wide[control]
            half = diff.sem()*t.ppf(.975,len(diff)-1)
            boot = np.random.default_rng(9456).integers(0,len(diff),(10000,len(diff)))
            ratio = wide.oracle.to_numpy()[boot].mean(1)/wide[control].to_numpy()[boot].mean(1)
            contrasts.append(dict(n=key[0],axis=key[1],budget=key[2],control=control,
                                  oracle=wide.oracle.mean(),baseline=wide[control].mean(),
                                  ratio=wide.oracle.mean()/wide[control].mean(),
                                  ratio_lo=np.quantile(ratio,.025),ratio_hi=np.quantile(ratio,.975),
                                  diff=diff.mean(),lo=diff.mean()-half,hi=diff.mean()+half))
    pd.DataFrame(contrasts).to_csv(ROOT/'contrasts.csv',index=False)


if __name__=='__main__':
    analyze()
