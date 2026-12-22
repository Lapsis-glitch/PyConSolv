"""Sensitivity of the packaged workflow benchmark to identity and pooling."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from validate_ensemble import PANEL,ARMS,SEEDS,OUT
from PyConSolv.ensemble import Options
from PyConSolv.ensemble.search import load_molecule,grouped
from PyConSolv.ensemble.identity import Identity
from PyConSolv.ensemble.workflow import _checksum

def audit():
    trial=pd.read_csv(OUT/'trials.csv')
    rows=[]
    issues=[]
    for name,smi in PANEL.items():
        mol=load_molecule(Options(smiles=smi))
        cases=trial[trial.name==name]
        entries=[]
        for r in cases.itertuples():
            key=f'{r.seed}-{r.arm}'
            folder=OUT/name/key
            kept={r['id'] for r in json.loads((folder/'gfn2.json').read_text())}
            valid=0
            for path in sorted((folder/'records').glob('gfn2-*.json')):
                entry=json.loads(path.read_text())
                assert entry.pop("checksum")==_checksum(entry)
                if "error" in entry:
                    issues.append(dict(name=name,key=key,reason=entry['error']))
                    continue
                valid+=1
                entries.append(dict(id=key+'/'+entry['id'],x=entry['x'],energy=entry['energy'],
                                    rescue=entry['rescue'],representative=entry['id'] in kept))
            assert valid==r.accepted
        for cut in [.2,.25,.3]:
            for all_hits in (False,True):
                candidates=[e for e in entries if all_hits or e['representative']]
                groups=grouped(candidates,Identity(mol,rmsd=cut))
                target=[g for g in groups if g['energy']<=groups[0]['energy']+3]
                by_id={e['id']:e for e in candidates}
                for r in cases.itertuples():
                    key=f'{r.seed}-{r.arm}/'
                    matched=[g for g in target if any(i.startswith(key) for i in g['members'])]
                    novel=sum(all(by_id[i]['rescue'] for i in g['members']) for g in matched)
                    if cut==.25 and not all_hits:
                        assert len(matched)==r.hits and len(target)==r.known
                    rows.append(dict(name=name,cut=cut,all_hits=all_hits,seed=r.seed,arm=r.arm,
                              hits=len(matched),known=len(target),rescue_only=novel))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'identity.csv',index=False)
    pd.DataFrame(issues).to_csv(OUT/'failures.csv',index=False)
    print(df.groupby(['cut','all_hits','arm'])[['hits','known','rescue_only']].sum())
    estimates=[]
    for (cut,all_hits),sub in df.groupby(['cut','all_hits']):
        scores=sub.pivot(index=['name','seed'],columns='arm',values='hits').groupby(level='name').mean()
        for arm in ['rescue','uniform','etkdg']:
            d=(scores[arm]-scores.energy).to_numpy()
            rng=np.random.default_rng(41182)
            low,high=np.quantile(rng.choice(d,(20000,len(d))).mean(axis=1),[.025,.975])
            estimates.append(dict(cut=cut,all_hits=all_hits,arm=arm,delta=d.mean(),lo=low,hi=high))
    print(pd.DataFrame(estimates).query('cut==.25'))
    pd.DataFrame(estimates).to_csv(OUT/'deltas.csv',index=False)

if __name__=='__main__': audit()
