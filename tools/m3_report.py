"""Secondary solvent contrasts, validation, and plots for the pilot."""
from m3_methods import ROOT,S,connected
from m3_analyze import read,ok,stats
from itertools import combinations
import numpy as np
import pandas as pd
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def audit():
    rows=[]
    for a in ('vac','water','chloroform','gx','mace','dft'):
        items=list(read(a).values())
        for r in items:
            if 'error' in r: continue
            assert connected(S[r['k']],np.array(r['x']))
            if 'modes' in r:
                assert len(r['modes'])==3*len(r['x'])
                assert min(sorted(r['modes'],key=abs)[6:])==r['freq']
            assert r['cpu']>=0
        rows.append(dict(method=a,**stats(items)))
    pd.DataFrame(rows).to_csv(ROOT/'audit.csv',index=False)
    print(pd.DataFrame(rows))
    table=pd.read_csv(ROOT/'sources.csv')
    curve=pd.read_csv(ROOT/'coverage.csv')
    for (k,a,b),g in curve.groupby(['k','source','target']):
        t=table[(table.k==k)&(table.method==b)].set_index('i')
        sel=table[(table.k==k)&(table.method==a)].dropna(subset=['rel']).sort_values('rel',kind='stable')
        assert len(t)==len(g)
        for j,c in enumerate(g.itertuples(),1):
            ids=sel.i.iloc[:j]
            n=t.loc[ids].query('rel<=3').cid.nunique()
            assert n==c.hits and c.known==t.query('rel<=3').cid.nunique()
    paired=pd.read_csv(ROOT/'paired.csv').query('cut==.25 & window==3')
    paths=pd.read_csv(ROOT/'paths.csv')
    for row in paired.itertuples():
        p=paths[(paths.k==row.k)&(paths.method==row.method)&(paths.rel<=3)&(paths.cid>=0)]
        assert row.known==p.cid.nunique()
        assert row.direct==p[p.arm=='raw'].cid.nunique()
        assert row.after_mm==p[p.arm=='mm'].cid.nunique()

def solvent():
    df=pd.read_csv(ROOT/'sources.csv')
    t=df[(df.method=='dft')&df.rel.notna()].copy()
    out=[]
    for solvent in ['water','chloroform']:
        energy=[]
        for r in t.itertuples():
            obj=json.loads((ROOT/'cpcm'/r.k/f'{solvent}-{r.i:03}.json').read_text())
            assert obj['i']==r.i and obj['k']==r.k
            energy.append(obj['E'])
        t[solvent]=energy
        t[solvent]-=t.groupby('k')[solvent].transform('min')
    t.to_csv(ROOT/'vertical.csv',index=False)
    for k,g in t.groupby('k'):
        # Keep a single lowest vacuum representative of each DFT class.
        h=g.sort_values('rel').drop_duplicates('cid')
        for name in ['water','chloroform']:
            x=h.rel.to_numpy()
            y=h[name].to_numpy()
            y-=min(y)
            i,j=np.triu_indices(len(h),1)
            mask=(np.abs(x[i]-x[j])>.3)&(np.abs(y[i]-y[j])>.3)
            out.append(dict(k=k,solvent=name,n=len(h),vacuum_best_penalty=y[x.argmin()],
                            vacuum_rank_of_new_best=y.argmin()+1,
                            inversions=int((mask&((x[i]-x[j])*(y[i]-y[j])<0)).sum()),
                            pairs=mask.sum(),max_relative_shift=max(abs(x-y))))
    df=pd.DataFrame(out)
    df.to_csv(ROOT/'solvent.csv',index=False)
    print(df.to_string(index=False))

def plot():
    df=pd.read_csv(ROOT/'coverage.csv').query("target=='dft'")
    names={'MMFF':'MMFF94','gx':'g-xTB','vac':'GFN2-xTB','mace':'MACE-OFF23'}
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharey=True)
    colors=['#8471aa','#006659','#c75129','#185da2']
    for ax,(k,name) in zip(axes.flat,zip(S,['Ethylene glycol','2-Methoxyethanol','1,2-Dimethoxyethane','1,4-Butanediol'])):
        sub=df[df.k==k]
        for (a,title),color in zip(names.items(),colors):
            s=sub[sub.source==a]
            ax.step(s['take'],100*s.hits/s.known,where='post',label=title,color=color,linewidth=1.8)
        s=sub[sub.source=='MMFF']
        ax.plot(s['take'],100*s.expected_random/s.known,'--',color='0.4',label='Random expectation')
        ax.set_title(f'{name}   ·   {int(s.known.iloc[0])} DFT classes',fontsize=11)
        ax.set_ylim(-1,104)
        ax.grid(alpha=.18)
        ax.set_xlim(1,len(s))
    fig.suptitle('Recovery of known gas-phase DFT classes within 3 kcal/mol',fontsize=14)
    fig.supxlabel('Number of MMFF sources promoted to DFT',y=.075)
    fig.supylabel('Classes recovered (%)')
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False)
    fig.tight_layout(rect=(.02,.105,1,.97))
    fig.savefig(ROOT/'recovery.png',dpi=180)

if __name__=='__main__':
    audit()
    solvent()
    plot()
