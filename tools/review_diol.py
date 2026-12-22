"""Post hoc M1 reviewer checks. Preserve frozen trials and denominator."""
from diol_amplitude import SEEDS, settings, diol, start
from diol import curvature, describe, TARGETS
from itertools import product
from analyze_sampling import pairwise, representatives, match, summarize
from PyConSolv.sampling.molecule import distances
from pathlib import Path
from itertools import groupby
import json
import numpy as np
import pandas as pd

ROOT = Path('runs/amplitude')
OUT = ROOT / 'review'
KEYS = ['parent', 'family', 'bb', 'oh']
CUTS = [2.5, 3., 3.5]
RADII = [.20, .25, .30]


def read(path):
    return json.loads(path.read_text())


def extended_grid(s, e0):
    base = start(s, np.full(5, np.pi))
    a = s.angles(base)
    rows = []
    for source in ['grid','dense']:
        group = []
        for r in read(Path('runs/diol') / (source + '.json')):
            if r['reason'] or r['energy'] > e0+3.5:
                continue
            if 'x' not in r:
                check = describe(s,s.relax(s.rotate(base, r['targets']-a)))
                assert not check['reason'] and abs(check['energy']-r['energy']) < 1e-7
                r['x'] = check['x']
            group.append(r)
        rows.extend(sorted(group,key=lambda r:r['energy']))
    return rows


def check_minimum(s, r):
    x = np.array(r['x'])
    c = curvature(s,x)
    b = curvature(s,x,h=2e-4)
    return dict(id=r['id'],energy=s.evaluate(x),gradient=np.max(abs(s.evaluate(x,True))),
                rank=len(c.cart[0]),minimum=c.cart[0].min(),negative=sum(c.cart[0]<-1e-7),
                minimum_2h=b.cart[0].min(),asymmetry=c.asymmetry)


def replay_targets(s, frozen):
    """Hold all five initial angles fixed across parents to isolate geometry memory."""
    refs = np.array([np.array(r["x"])[s.path] for r in frozen["refs"]])
    replay = []
    for p, targets in frozen["parents"].items():
        x = s.relax(start(s,targets)).x
        angles = s.angles(x)
        for i, t in enumerate(product(TARGETS, repeat=5)):
            y = s.rotate(x,t-angles)
            assert np.max(abs(np.angle(np.exp(1j*(s.angles(y)-t))))) < 1e-8
            r = describe(s,s.relax(y))
            gid = ""
            if not r["reason"] and r["energy"] <= frozen["cut"]:
                d = distances(np.asarray(r["x"])[s.path],refs)
                assert min(d) < .25
                gid = frozen["refs"][d.argmin()]["id"]
            replay.append(dict(parent=p,index=i,reason=r["reason"],label=r["label"],
                               energy=r["energy"],reference=gid))
    df = pd.DataFrame(replay)
    df.to_csv(OUT/"paired_targets.csv",index=False)
    print("grid support",df[df.reference!=""].groupby("parent").reference.nunique())
    for col in ["label","reference"]:
        wide = df.pivot(index="index",columns="parent",values=col)
        print(col,"differences",(wide.extended!=wide.folded).sum())


def main():
    OUT.mkdir(exist_ok=True)
    s = diol()
    frozen = read(ROOT/'reference.json')
    replay_targets(s, frozen)
    e0 = frozen['cut']-3.
    checks = pd.DataFrame([check_minimum(s,r) for r in frozen['refs']])
    checks.to_csv(OUT/'hessians.csv',index=False)
    print(checks[['gradient','minimum','minimum_2h','negative','rank']].agg(['min','max']),flush=True)
    rows = extended_grid(s,e0)
    # First collapse numerically identical grid relaxations before comparing radii.
    base = []
    ref = []
    for r in rows:
        x = np.array(r['x'])[s.path]
        if not base or min(distances(x,base))>.001:
            base.append(x)
            ref.append(r)
    xyz = np.array(base)
    proper = pairwise(xyz,xyz)
    both = np.minimum(proper,pairwise(-xyz,xyz))
    variants = {}
    counts = []
    for cut in CUTS:
        eligible = [i for i,r in enumerate(ref) if r['energy']<=e0+cut]
        for rad in RADII:
            for mirror,dist in [(False,proper),(True,both)]:
                idx = representatives(dist,eligible,rad)
                ids = [ref[i]['id'] for i in idx]
                if (cut,rad,mirror)==(3.,.25,False):
                    assert ids==[r['id'] for r in frozen['refs']]
                variants[cut,rad,mirror] = idx
                counts.append(dict(window=cut,radius=rad,mirror=mirror,n=len(idx),
                                   grid=sum(g.startswith('g') for g in ids)))
    print(pd.DataFrame(counts),flush=True)
    pd.DataFrame(counts).to_csv(OUT/'denominators.csv',index=False)
    scores, outside, hits = [],[],[]
    for seed in SEEDS:
        for tag,group in groupby(read(ROOT/f'seed-{seed}.json'),lambda r:tuple(r[k] for k in KEYS)):
            meta = dict(zip(KEYS,tag),seed=seed)
            data = [r for r in group if not r['reason'] and r['energy']<=e0+3.5]
            y = np.array([np.array(r['x'])[s.path] for r in data])
            cross = pairwise(y,xyz)
            within = pairwise(y,y)
            cross_m = np.minimum(cross,pairwise(-y,xyz))
            within_m = np.minimum(within,pairwise(-y,y))
            for j,r in enumerate(data):
                if cross[j].min()>.25:
                    outside.append(dict(**meta,attempt=r['attempt'],energy=r['energy'],nearest=cross[j].min(),label=r['label']))
            for (cut,rad,mirror),idx in variants.items():
                D = within_m if mirror else within
                X = (cross_m if mirror else cross)[:,idx]
                for axis,limit in [('cold',.1),('attempt',32)]:
                    order = sorted((j for j,r in enumerate(data) if r[axis]<=limit and r['energy']<=e0+cut),
                                   key=lambda j:data[j]['energy'])
                    chosen = representatives(D,order,rad)
                    score = dict(**meta,window=cut,radius=rad,mirror=mirror,axis=axis,
                                 recall=match(X[chosen],rad)/len(idx))
                    if (cut,rad,mirror)==(3.,.25,False):
                        score.update(grid=match(X[chosen,:46],rad)/46,
                                     shifted=match(X[chosen,46:],rad)/4)
                        for k,col in enumerate(idx):
                            hits.append(dict(**meta,axis=axis,id=ref[col]['id'],
                                             found=bool(np.any(X[chosen,k]<=rad))))
                    scores.append(score)
    pd.DataFrame(hits).to_csv(OUT/'hits.csv',index=False)
    pd.DataFrame(outside, columns=KEYS+['seed','attempt','energy','nearest','label']).to_csv(OUT/'outside.csv',index=False)
    print('outside expanded reference',len(outside),flush=True)
    d = pd.DataFrame(scores)
    d.to_csv(OUT/'by_seed.csv',index=False)
    keys = KEYS+['window','radius','mirror','axis']
    d.groupby(keys)[['recall','grid','shifted']].mean().to_csv(OUT/'means.csv')
    sub = d[(d.bb=='high')&(d.oh=='high')&(d.window==3)&(d.radius==.25)&~d.mirror]
    by = ['parent','axis','seed']
    cols = ['recall','grid','shifted']
    diff = sub[sub.family=='continuous'].set_index(by)[cols]-sub[sub.family=='discrete'].set_index(by)[cols]
    summarize(diff.reset_index(),['parent','axis'],cols).to_csv(OUT/'continuous_minus_discrete.csv',index=False)
    for p in frozen['parents']:
        x = np.array(read(Path('runs/diol')/(p+'.json'))['parent']['x'])
        for level in ['low','high']:
            sigma = settings(s.angles(x),'continuous',level,level)[1]
            print(p,level,'first circular moment',np.exp(-.5*sigma**2))


if __name__ == '__main__':
    main()
