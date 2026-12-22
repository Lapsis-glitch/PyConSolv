"""Reconstruct choices from recorded class IDs and integrate the M2.1 curves independently."""
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, stdev
import pandas as pd
import numpy as np
from scipy.stats import t
from m21_run import ROOT, VacuumDiol, relax, verify

LOCK = '1675a06e4a768ec970e8c4eac252af4ffc73e7d635e36012b35c430eba4bd3e9'


def audit(path):
    report = json.loads(path.read_text())
    row = report['summary']
    start, seed, arm = row['start'], row['seed'], row['arm']
    assert path.stem == f'{start}-{seed:02d}-{arm}'
    times = np.sort(list(report['discoveries'].values()))
    edges = np.r_[10000., times[times > 10000], 1e6]
    auc = np.dot(np.searchsorted(times, edges[:-1], side='right'), np.diff(np.log10(edges))) / 2
    assert abs(auc-row['auc']) < 1e-8
    for b in (20000, 1000000):
        assert np.sum(times <= b) == row[f'b{b}']
    with np.load(ROOT/'trials'/(path.stem+'.npz')) as file:
        data = {k:file[k] for k in ('cost','start_cost','reason','parent','parent_energy',
                                    'gid','novel','energy','gradients','energies','residual')}
    cost = data['cost']
    ok = data['reason'] == ''
    assert (data['residual'][ok] <= .001).all()
    assert np.array_equal(data['gradients'], data['energies'])
    steps = data['gradients'] + (1+ok.astype(int))*1.1994496031600403
    assert np.allclose(data['start_cost']+steps.cumsum(), cost, rtol=0, atol=1e-5)
    assert cost[-2] < 1e6 <= cost[-1] and np.isin(times, cost).all()
    assert np.sum(cost <= 1e6) == row['attempts']
    x = json.loads((ROOT/'starts.json').read_text())[start]['x']
    initial = relax(VacuumDiol(8), np.array(x))
    rng = np.random.default_rng([lock['master'], lock['starts'].index(start), seed])
    e = np.full(len(cost)+1, np.inf)
    credit, work = np.zeros_like(e), np.zeros_like(e)
    e[0] = best = initial.energy
    n = 1
    for i, step in enumerate(steps):
        u, v = rng.random(2)
        rng.normal(size=9)
        p = -1
        if u >= .2:
            ids = np.where(e[:n] <= best+3)[0]
            if u < .4 or arm == 'uniform':
                p = ids[math.floor(v*len(ids))]
            else:
                w = np.exp((best-e[ids])/.75)
                if arm == 'archive':
                    w *= (credit[ids]+2.5)/(work[ids]+2500)
                p = ids[np.searchsorted(np.cumsum(w)/w.sum(), v)]
        assert p == data['parent'][i]
        assert data['parent_energy'][i] == (e[p] if p>=0 else initial.energy)
        j = data['gid'][i]
        assert (j >= 0) == ok[i] and j <= n
        fresh = j == n
        if j >= 0:
            e[j] = min(e[j], data['energy'][i])
            best = min(best, e[j])
            n += int(fresh)
        novel = fresh and e[j] <= best+3
        assert novel == data['novel'][i]
        if p >= 0:
            work[p] = work[p]*.9 + step
            credit[p] = credit[p]*.9 + int(novel)
    return dict(seed=seed, start=start, arm=arm, auc=auc, early=row['b20000'],
                choices=len(cost), restarts=int((data['parent']<0).sum()))


if __name__ == '__main__':
    verify()
    assert hashlib.sha256((ROOT/'lock.json').read_bytes()).hexdigest() == LOCK
    lock = json.loads((ROOT/'lock.json').read_text())
    decision = json.loads((ROOT/'decision.json').read_text())
    files = sorted((ROOT/'scores').glob('*.json'))
    assert len(files) == 450
    with ProcessPoolExecutor(12) as pool:
        df = pd.DataFrame(pool.map(audit, files))
    df.to_csv(ROOT/'audit.csv', index=False)
    assert len(df.groupby(['seed','start','arm'])) == 450
    for result in decision['comparisons'] + decision['guardrails']:
        if 'contrast' in result:
            a,b = result['contrast'].split('/')
            x = df.pivot(index=['seed','start'], columns='arm', values='auc')
            d = np.log(x[a]/x[b])
            transform = math.exp
            key = 'ratio'
        else:
            a = result['arm']
            b = 'energy' if a=='archive' else 'archive'
            x = df.pivot(index=['seed','start'], columns='arm', values='early')
            d = x[a]-.9*x[b]
            if result['group']=='trans':
                d = d.loc[d.index.get_level_values('start')=='trans']
            transform = float
            key = 'delta'
        vals = [mean(d.loc[i]) for i in range(30)]
        width = t.ppf(.975,29)*stdev(vals)/math.sqrt(30)
        for k,m in zip(('lo',key,'hi'),(-1,0,1)):
            assert abs(transform(mean(vals)+m*width)-result[k]) < 1e-8
    print(len(df), 'trials verified, including', df.choices.sum(), 'parent decisions')
