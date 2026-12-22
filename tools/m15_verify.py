"""Cross-backend reference stability, source coverage and disjoint block checks."""
from m15_screen import ROOT, VacuumDiol, WORKERS
from m15_analyze import load
from PyConSolv.sampling.molecule import distances
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from rdkit import Chem


def native(job):
    n, r = job
    s = VacuumDiol(n)
    x = np.array(r['x'])
    result = s.relax(x)
    return dict(n=n,proper=r['proper'],reason=result.reason,
                rmsd=distances(result.x[s.path],[x[s.path]])[0],
                energy_change=result.energy-r['energy'],residual=result.residual)


def verify():
    jobs = [(n,r) for n in (4,8) for r in load(f'c{n}_frozen')['refs']]
    with ProcessPoolExecutor(WORKERS) as pool:
        native_df = pd.DataFrame(pool.map(native,jobs,chunksize=20))
    native_df.to_csv(ROOT/'native_stability.csv',index=False)
    print(native_df.groupby(['n','reason']).size())
    print(native_df[['rmsd','energy_change','residual']].abs().max())
    for path in ROOT.glob('*.sdf'):
        records = list(Chem.SDMolSupplier(str(path), removeHs=False))
        assert all(records) and len({m.GetProp('_Name') for m in records})==len(records)
        print(path,len(records))
    ref = pd.read_csv(ROOT/'c8_reference.csv').drop_duplicates('merged')
    blocks, coverage = [], []
    a = pd.read_csv(ROOT/'c8_attempts.csv')
    panel = set(a.parent_merged)
    for (arm,group), b in a.groupby(['arm',(a.seed-9300)//4]):
        assert b.gradients.sum()>=500000
        for budget in [20000,200000,500000]:
            prefix = b[b.gradients.cumsum()<=budget]
            ids = set(prefix.loc[prefix.merged>=0,'merged'])
            blocks.append(dict(arm=arm,group=group,budget=budget,unique=len(ids),
                               nonpanel=len(ids-panel),attempts=len(prefix)))
            for sources,d in ref.groupby('merged_sources'):
                matched = len(ids&set(d.merged))
                coverage.append(dict(arm=arm,group=group,budget=budget,sources=sources,
                                     matched=matched,total=len(d),recall=matched/len(d)))
    pd.DataFrame(blocks).to_csv(ROOT/'disjoint.csv',index=False)
    pd.DataFrame(coverage).to_csv(ROOT/'coverage.csv',index=False)
    print(pd.DataFrame(blocks).pivot(index=['budget','group'],columns='arm',values='unique'))
    print(pd.DataFrame(blocks).groupby(['budget','arm']).mean())
    md = []
    for path in sorted((ROOT/'sources').glob('md-*.npz')):
        t = np.load(path)['temperatures']
        md.append(dict(batch=path.stem,mean=t.mean(),sd=t.std(),samples=len(t)))
    pd.DataFrame(md).to_csv(ROOT/'md.csv',index=False)


if __name__=='__main__':
    verify()
