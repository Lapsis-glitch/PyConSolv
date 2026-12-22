"""Small acyclic C/H/O panel. The path includes terminal hydroxyl hydrogens."""
from itertools import product
from pathlib import Path
import json
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem as A, rdMolTransforms as T

ROOT=Path("runs/m3")
MOLS=dict(EG="OCCO",ME="COCCO",DME="COCCOC",BD="OCCCCO")
SEED=872305

def path_atoms(m):
    p=[a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum()>1]
    def h(i):
        return next(a.GetIdx() for a in m.GetAtomWithIdx(i).GetNeighbors() if a.GetAtomicNum()==1)
    return ([h(p[0])] if m.GetAtomWithIdx(p[0]).GetSymbol()=="O" else [])+p+(
        [h(p[-1])] if m.GetAtomWithIdx(p[-1]).GetSymbol()=="O" else [])

def canon(t,reverse):
    inv=tuple((-k)%3 for k in t)
    return min([t,inv]+([t[::-1],inv[::-1]] if reverse else []))

def generate(name):
    m=Chem.AddHs(Chem.MolFromSmiles(MOLS[name]))
    assert A.EmbedMolecule(m,randomSeed=SEED)==0
    assert A.MMFFOptimizeMolecule(m,maxIters=2000)==0
    p=path_atoms(m)
    n=len(p)-3
    labels=list(product(range(3),repeat=n))
    assert len({canon(t,name!="ME") for t in labels})==(70 if n==5 else 14 if name=="ME" else 10)
    rng=np.random.default_rng([SEED,list(MOLS).index(name)])
    # 0 denotes trans, 1 and 2 opposite gauche states.
    draws=[(kind,(180+np.array(t)*120+shift)%360) for kind,shift in [('grid',0),('shift',30)] for t in labels]
    draws += [('random',a) for a in rng.uniform(-180,180,(64,n))]
    rows=[]
    for i,(kind,angles) in enumerate(draws):
        c=Chem.Mol(m)
        conf=c.GetConformer()
        for j,a in enumerate(angles):
            T.SetDihedralDeg(conf,*p[j:j+4],float(a))
        raw=conf.GetPositions()
        assert max(abs((T.GetDihedralDeg(conf,*p[j:j+4])-a+180)%360-180) for j,a in enumerate(angles))<1e-5
        props=A.MMFFGetMoleculeProperties(c,mmffVariant='MMFF94')
        f=A.MMFFGetMoleculeForceField(c,props)
        import time
        begin=time.process_time()
        status=f.Minimize(maxIts=3000,forceTol=1e-5,energyTol=1e-10)
        rows.append(dict(i=i,kind=kind,raw=raw.tolist(),mm=conf.GetPositions().tolist(),
                         E=f.CalcEnergy(),status=status,cpu=time.process_time()-begin))
    return dict(name=name,path=p,symbols=[a.GetSymbol() for a in m.GetAtoms()],
                bonds=[[b.GetBeginAtomIdx(),b.GetEndAtomIdx()] for b in m.GetBonds()],rows=rows)

if __name__=="__main__":
    panel={k:generate(k) for k in MOLS}
    for k,m in panel.items():
        print(k,m['path'],len(m['rows']),sum(r['status']!=0 for r in m['rows']))
    with (ROOT/'panel.json').open('x') as out:
        json.dump(panel,out,allow_nan=False)
