"""Post hoc horizon and coverage checks. Permutations reuse existing blocks."""
from m15_screen import ARMS, ROOT, SEEDS, VacuumDiol
from m15_analyze import load
from m15_freeze import Index, validate_minimum
from PyConSolv.sampling.counted import minimize
from PyConSolv.sampling.molecule import distances
from rdkit import Chem
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def horizons(n):
    a = pd.read_csv(ROOT/f'c{n}_attempts.csv')
    ref = pd.read_csv(ROOT/f'c{n}_reference.csv')
    panel = set(ref.loc[load('screen')[f'c{n}']['panel'],'merged'])
    assert (a.gradients==a.energies).all()
    assert a.groupby(['arm','seed']).size().eq(10*len(load('screen')[f'c{n}']['panel'])).all()
    budgets = np.unique(np.r_[5000,20000,40000,100000,200000,500000,1000000,2000000,
                               np.arange(50000,2600001,50000)])
    budgets = budgets[budgets<=a.groupby('arm').gradients.sum().min()]
    curves = []
    rng = np.random.default_rng(9541)
    groups = {key:g[['gradients','merged']].to_numpy(dtype=int) for key,g in a.groupby(['arm','seed'])}
    for i in range(500):
        order = rng.permutation(SEEDS)
        for arm in ARMS:
            cost, hit = np.concatenate([groups[arm,seed] for seed in order]).T
            first = np.full(ref.merged.nunique(),cost.sum()+1)
            mask = hit>=0
            np.minimum.at(first,hit[mask],cost.cumsum()[mask])
            unique = np.searchsorted(np.sort(first),budgets,side='right')
            first[list(panel)] = cost.sum()+1
            disjoint = np.searchsorted(np.sort(first),budgets,side='right')
            curves.extend(zip([arm]*len(budgets),budgets,unique,disjoint))
    summary = pd.DataFrame(curves,columns=['arm','gradients','unique','nonpanel']).groupby(['gradients','arm']).mean()
    summary.to_csv(ROOT/f'c{n}_horizon.csv')
    print(n,summary.unique.unstack().reindex([20000,100000,200000,500000,1000000,2000000,2600000]))
    print('nonpanel',summary.nonpanel.unstack().reindex([20000,200000,1000000,2600000]))
    if n==8:
        fig,ax=plt.subplots(figsize=(8,4.6))
        for arm,d in summary.unique.unstack().items():
            ax.plot(d.index/1000,d,label=arm)
        ax.set(xlabel='Cumulative gradient calls (thousands)',ylabel='Distinct octanediol classes',
               title='One-step discovery from pooled trial blocks')
        ax.legend()
        fig.tight_layout()
        fig.savefig(ROOT/'horizon.png',dpi=150)
        plt.close(fig)
        fixed = set(a[(a.arm=='fixed')&(a.merged>=0)].merged)
        oracle = set(a[(a.arm=='oracle')&(a.merged>=0)].merged)
        print('oracle only',len(oracle-fixed),'fixed only',len(fixed-oracle))
    stats = []
    for arm,g in a.groupby('arm'):
        for seed,block in g.groupby('seed'):
            prefix = block[block.gradients.cumsum()<=20000]
            stats.append(dict(arm=arm,seed=seed,unique=prefix.loc[prefix.merged>=0,'merged'].nunique()))
    original = pd.read_csv(ROOT/'by_seed.csv')
    original = original[(original.n==n)&(original.axis=='gradients')&(original.budget==20000)]
    assert len(original.merge(pd.DataFrame(stats), on=['arm','seed','unique']))==60
    return a


def audit_missing(a):
    s = VacuumDiol(8)
    ref = load('c8_frozen')['refs']
    coords = np.array([np.array(r['x'])[s.path] for r in ref])
    ix = Index(s.path,20)
    rows = []
    with Chem.SDWriter(str(ROOT/'c8_additional.sdf')) as writer:
        for r in a[a.low&(a.proper<0)].itertuples():
            j = r.attempt-1
            path = ROOT/'screen'/f'c8-{r.seed}-{r.arm}-{j//50*50:04d}.npz'
            x = np.load(path)['x'][j%50]
            if ix.find(x)>=0:
                continue
            gid = ix.add(x)
            m = minimize(s,x)
            check = validate_minimum((8,m.x))
            assert not m.reason and check['minimum']>0
            record = dict(gid=gid,merged=r.merged,energy=r.energy,delta=m.energy-r.energy,
                          nearest=min(distances(x[s.path],coords)),reflected=min(distances(-x[s.path],coords)),**check)
            rows.append(record)
            mol = s.at(x)
            mol.SetProp('_Name',f'C8-additional-{gid}')
            for k,v in record.items():
                mol.SetProp(k,str(v))
            writer.write(mol)
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(ROOT/'additional.csv',index=False)


if __name__=='__main__':
    horizons(4)
    audit_missing(horizons(8))
