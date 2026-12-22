"""Score paired diol trials against the frozen union, outside method clocks."""
from diol_amplitude import SEEDS, TIMES, N, diol
from analyze_sampling import pairwise, representatives, match, summarize, write
from itertools import groupby
from pathlib import Path
import json
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem

KEY = ['parent', 'family', 'bb', 'oh']
AXES = ['axis', 'budget']


def contrasts(df):
    """Simple effects within each seed, fixing the other two factors."""
    factors = dict(family=('discrete', 'continuous'), bb=('high', 'low'), oh=('high', 'low'))
    out = []
    for factor, (positive, negative) in factors.items():
        others = [k for k in KEY if k != factor] + AXES + ['seed']
        groups = df.set_index(others + [factor])
        values = ['recall', 'heavy', 'contacts', 'attempted', 'unique']
        delta = groups.xs(positive, level=factor)[values] - groups.xs(negative, level=factor)[values]
        out.append(delta.assign(**{factor: 'contrast'}, effect=factor).reset_index())
    return pd.concat(out, ignore_index=True)


def analyze(root):
    def load(name):
        return json.loads((root/(name+'.json')).read_text())
    def csv(data, name):
        pd.DataFrame(data).drop(columns=['x'], errors='ignore').to_csv(root/(name+'.csv'), index=False)
    s = diol()
    ref = load('reference')
    refs = ref['refs']
    csv(refs, 'reference')
    with Chem.SDWriter(str(root/'reference.sdf')) as writer:
        for r in refs:
            write(writer, s, r, r['id'])
    def xyz(rows, path):
        return np.array([np.array(r['x'])[path] for r in rows])
    definitions = {}
    for key, path, radius in [('recall', s.path, .25), ('strict', s.path, .15), ('heavy', list(range(6)), .25)]:
        x = xyz(refs, path)
        idx = representatives(pairwise(x,x), range(len(x)), radius)
        definitions[key] = (path, radius, x[idx])
    print('denominators', {k:len(v[2]) for k,v in definitions.items()}, flush=True)
    contacts = np.array([r['contact'] for r in refs])
    scores, attempts, costs = [], [], []
    best = {}
    for seed in SEEDS:
        for tag, block in groupby(load(f'seed-{seed}'), lambda r: tuple(r[k] for k in KEY)):
            meta = dict(zip(KEY, tag), seed=seed)
            rows = list(block)
            assert len(rows) >= N and rows[-1]['warm'] >= max(TIMES)
            assert all(abs(r['cold']-r['warm']-r['setup'])<1e-10 for r in rows)
            for r in rows:
                r['id'] = '-'.join([*tag, str(seed), str(r['attempt'])])
                r['low'] = not r['reason'] and r['energy']<=ref['cut']
            attempts.extend(rows)
            hits = [r for r in rows if r['low']]
            geom = {}
            for key, (path, radius, x) in definitions.items():
                y = xyz(hits, path)
                geom[key] = pairwise(y,y), pairwise(y,x), radius
            for r,d in zip(hits,geom['recall'][1]):
                r['nearest_A'] = d.min()
                if d.min() <= .25:
                    gid = refs[d.argmin()]['id']
                    r['reference_match'] = gid
                    if gid not in best or best[gid]['energy']>r['energy']:
                        best[gid] = r
            for axis, points in [('attempt', [1,4,8,16,N]), ('cold', TIMES), ('warm', TIMES)]:
                for point in points:
                    sub = [r for r in hits if r[axis]<=point]
                    order = sorted(range(len(sub)), key=lambda j:sub[j]['energy'])
                    stats = dict(**meta,axis=axis,budget=point,attempted=sum(r[axis]<=point for r in rows))
                    for key,(within,cross,rad) in geom.items():
                        idx = representatives(within,order,rad)
                        count = match(cross[idx],rad)
                        stats[key] = count/cross.shape[1]
                        if key=='recall':
                            stats['unique'] = len(idx)
                            stats['contacts'] = match(cross[idx][:,contacts],rad)/contacts.sum()
                            assert count == len({r['reference_match'] for r in sub if 'reference_match' in r})
                    scores.append(stats)
            fixed = rows[:N]
            costs.append(dict(**meta, setup=rows[0]['setup'], calibration=rows[0]['calibration'],
                              **{k:np.mean([r[k] for r in fixed]) for k in ['proposal','relaxation','identity']},
                              failures=sum(bool(r['reason']) for r in fixed)))
    with Chem.SDWriter(str(root/'discovered.sdf')) as writer:
        for gid,r in best.items():
            write(writer,s,r,gid+'-'+r['id'])
    csv(attempts,'attempts')
    csv(costs,'costs_by_seed')
    csv(pd.DataFrame(costs).drop(columns='seed').groupby(KEY).mean().reset_index(),'costs')
    fixed = pd.DataFrame(attempts)
    fixed = fixed[fixed.attempt<=N]
    fixed.groupby(KEY+['reason']).size().rename('count').to_csv(root/'failures.csv')
    amplitudes = []
    for tag, part in fixed.groupby(KEY):
        rms = np.degrees(np.sqrt(np.mean(np.square(part.increments.tolist()),axis=0)))
        for j,(measured,target) in enumerate(zip(rms,np.degrees(part.target.iloc[0]))):
            amplitudes.append(dict(zip(KEY,tag),rotor=j,measured=measured,target=target))
    csv(amplitudes,'amplitudes')
    d = pd.DataFrame(scores)
    csv(d,'by_seed')
    metrics = ['recall','unique','heavy','strict','contacts','attempted']
    csv(summarize(d, KEY+AXES,metrics),'summary')
    paired = contrasts(d)
    csv(paired,'paired')
    ci = summarize(paired, KEY+AXES+['effect'], [k for k in metrics if k!='strict'])
    csv(ci,'paired_summary')
    # Average within seed before estimating uncertainty. The same normal draws
    # are shared by every arm and parent in that seed.
    marginal_keys = ['parent', 'effect', *AXES]
    per_seed = paired.groupby(marginal_keys + ['seed'])[metrics[:3]].mean().reset_index()
    csv(per_seed, 'main_effects_by_seed')
    csv(summarize(per_seed, marginal_keys, metrics[:3]), 'main_effects')
    # Recount by periodic torsion labels independently of RMSD assignments.
    labels = {r['label'] for r in refs}
    assert len(labels) == len(refs)
    raw = pd.DataFrame(attempts)
    eligible = raw[(raw.status == 'ok') & (raw.energy <= ref['cut'])]
    assert set(eligible.label) <= labels
    for (axis, budget), block in d.groupby(AXES):
        grouped = eligible[eligible[axis] <= budget].groupby(KEY + ['seed'])
        counts = grouped.label.nunique()
        actual = block.set_index(KEY + ['seed']).recall
        assert np.allclose(counts.reindex(actual.index, fill_value=0)/len(labels), actual)
    print('Independent label recount passed for', len(d), 'trial endpoints')
    fig,axes = plt.subplots(2,2,figsize=(10,7),sharey=True)
    for line,parent in zip(axes,['extended','folded']):
        for ax,axis in zip(line,['attempt','cold']):
            sub = d[(d.parent==parent)&(d.axis==axis)]
            for (family,bb,oh),part in sub.groupby(KEY[1:]):
                g = part.groupby('budget').recall.mean()
                color = ['#15638c','#dd7142','#208350','#873e87'][2*(bb=='high')+(oh=='high')]
                ax.plot(g.index*(1 if axis=='attempt' else 1000),g.values*100,
                        color=color,marker='o',ms=3,linestyle='-' if family=='discrete' else '--',
                        label=f'{family}  {bb}/{oh}')
            ax.set(xlabel='Attempts' if axis=='attempt' else 'Cold time (ms)',ylabel=parent.title()+' recall (%)',ylim=(0,60))
            ax.grid(alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=4,fontsize=8)
    fig.suptitle('1,4-Butanediol  |  backbone / OH amplitude')
    fig.tight_layout(rect=(0,.08,1,.97))
    fig.savefig(root/'discovery.png',dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    analyze(Path(sys.argv[1]))
