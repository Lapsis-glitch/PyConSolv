"""Energy-ordered reference clustering, source overlap and minimum validation."""
from m15_reference import ROOT, WORKERS, VacuumDiol, save
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.spatial.distance import pdist, cdist
from PyConSolv.sampling.molecule import distances, label
from PyConSolv.sampling.modes import curvature


class Index:
    """Exact Kabsch check after a conservative pair-distance lower bound."""
    def __init__(self, path, capacity, mirror=False, radius=.25):
        self.path = path
        self.radius = radius
        self.mirror = mirror
        self.size = 0
        self.xyz = np.empty((capacity,len(path),3))
        self.features = np.empty((capacity,len(path)*(len(path)-1)//2))

    def add(self, x):
        i = self.size
        self.xyz[i] = x[self.path]
        self.features[i] = pdist(self.xyz[i])
        self.size += 1
        return i

    def find(self, x):
        if not self.size:
            return -1
        y = x[self.path]
        # For centered residuals e_i the sum of squared pair residuals is
        # N sum |e_i|². Reflection preserves the pair-distance fingerprint.
        lb = cdist([pdist(y),pdist(y[::-1])],self.features[:self.size])
        idx = np.flatnonzero(lb.min(axis=0)<=len(y)*self.radius+1e-10)
        if not len(idx):
            return -1
        d = distances(y,self.xyz[idx])
        if self.mirror:
            d = np.minimum(d,distances(-y,self.xyz[idx]))
        return int(idx[d.argmin()]) if min(d)<=self.radius else -1

    def assign(self, x):
        i = self.find(x)
        return self.add(x) if i<0 else i


def validate_minimum(job):
    n,x = job
    s = VacuumDiol(n)
    c = curvature(s,x)
    return dict(minimum=float(c.cart[0].min()),asymmetry=float(c.asymmetry),
                gradient=float(np.max(abs(s.evaluate(x,True)))),
                label=label(s.angles(x))[0],oo=float(np.linalg.norm(x[0]-x[n+1])))


def load_sources():
    batches, xyz = [], []
    for path in sorted((ROOT/'sources').glob('*.npz')):
        with np.load(path) as a:
            df = pd.DataFrame({k:a[k] for k in ['reason','initial','energy','residual','energies','gradients','iterations']})
            df['source'] = path.stem.split('-')[0]
            df['batch'] = path.stem
            df['offset'] = np.arange(len(df))
            batches.append(df)
            xyz.append(a['x'])
    data = pd.concat(batches,ignore_index=True)
    counts = json.loads((ROOT/'manifest.json').read_text())['counts']
    if data.source.value_counts().to_dict()!=counts:
        raise ValueError('incomplete source runs')
    return data,np.concatenate(xyz)


def freeze(n):
    s = VacuumDiol(n)
    if n==8:
        df,xyz = load_sources()
    else:
        frozen = json.loads(Path('runs/amplitude/reference.json').read_text())['refs']
        xyz = np.array([r['x'] for r in frozen])
        df = pd.DataFrame(dict(energy=[r['energy'] for r in frozen], reason='',
                               source=['grid' if r['id'].startswith('g') else 'shifted' for r in frozen]))
    e0 = df.loc[df.reason=='','energy'].min()
    order = df[(df.reason=='')&(df.energy<=e0+3)].sort_values('energy').index
    print(n,e0,len(order),flush=True)
    indices = [Index(s.path,len(order),mirror=flag) for flag in [False,True]]
    ids = [-np.ones(len(df),int) for _ in indices]
    for j in order:
        for index,col in zip(indices,ids):
            col[j] = index.assign(xyz[j])
    df['proper'], df['merged'] = ids
    df.to_csv(ROOT/f'c{n}_sources.csv',index=False)
    members = df.loc[order]
    chosen = members.drop_duplicates('proper').copy()
    print('classes',n,len(chosen),members.merged.nunique(),flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        checks = list(pool.map(validate_minimum, [(n,xyz[i]) for i in chosen.index],chunksize=4))
    records = []
    with Chem.SDWriter(str(ROOT/f'c{n}_reference.sdf')) as writer:
        for (j,r),check in zip(chosen.iterrows(),checks):
            group = members[members.proper==r.proper]
            union = members[members.merged==r.merged]
            entry = dict(proper=int(r.proper),merged=int(r.merged),energy=r.energy,
                         delta=r.energy-e0,sources='+'.join(sorted(set(group.source))),
                         merged_sources='+'.join(sorted(set(union.source))),**check)
            m = s.at(xyz[j])
            m.SetProp('_Name',f'C{n}-{r.proper}')
            for k,v in entry.items():m.SetProp(k,str(v))
            writer.write(m)
            records.append(dict(**entry,x=xyz[j].tolist()))
    table = pd.DataFrame(records).drop(columns='x')
    table.to_csv(ROOT/f'c{n}_reference.csv',index=False)
    print(table.drop_duplicates('merged').merged_sources.value_counts(),
          table.minimum.min(),table.gradient.max(),flush=True)
    if table.minimum.min()<=0 or table.gradient.max()>1e-3:
        raise ValueError('inspect failed stationary points')
    save(ROOT/f'c{n}_frozen.json',dict(minimum=e0,cut=e0+3,refs=records))


if __name__=='__main__':
    freeze(4)
    freeze(8)
