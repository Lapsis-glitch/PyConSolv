"""Small synthetic M3 checks, independent of production files and external executables."""
from pathlib import Path
import numpy as np
import pytest


@pytest.fixture
def pilot(monkeypatch, tmp_path):
    import json
    import sys
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'tools'))
    monkeypatch.chdir(tmp_path)
    root=tmp_path/'runs/m3'
    root.mkdir(parents=True)
    (root/'panel.json').write_text(json.dumps({k:dict(path=list(range(6))) for k in ['ME','EG']}))
    for k in ['m3_methods','m3_analyze']:
        monkeypatch.delitem(sys.modules,k,raising=False)
    import m3_methods as m, m3_analyze as a
    yield m,a
    for k in ['m3_methods','m3_analyze']:
        sys.modules.pop(k,None)


def test_symmetry(pilot):
    m,_=pilot
    rng=np.random.default_rng(42)
    x=rng.normal(size=(6,3))
    x-=x.mean(axis=0)
    y=x@np.diag([-1,1,1])
    assert m.same(x,y,False)
    assert m.same(x,y[::-1],True)
    assert not m.same(x,y[::-1],False)
    rows=[dict(x=x,E=1.),dict(x=y[::-1],E=1.02),dict(x=x,E=1.20)]
    assert m.cluster('EG',rows)==2
    assert m.cluster('ME',rows)==3


def test_budget(pilot):
    _,a=pilot
    c=np.array([[1.,1.,1.],[2.,2.,2.]])
    labels=np.array([[1,1,-1],[0,1,2]])
    assert a.match_budget(c,labels,rep=3)==(3.,1.,1.)
    assert a.random_hits([2,1],4,1)==pytest.approx(.75)
    assert a.random_hits([2,1],4,4)==2
    assert not a.ok(dict(E=-1,freq=-10))
    assert not a.ok(dict(error='connectivity'))


@pytest.mark.parametrize('name,count',[('EG',10),('DME',10),('ME',14),('BD',70)])
def test_orbits(pilot,name,count):
    from m3_panel import canon
    from itertools import product
    assert len({canon(t,name!='ME') for t in product(range(3),repeat=5 if name=='BD' else 3)})==count
