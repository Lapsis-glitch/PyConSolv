"""Counted relaxation, constrained scope of diol identity and MD smoke tests."""
from pathlib import Path
import numpy as np
import pytest
from PyConSolv.sampling.counted import VacuumDiol, minimize
from PyConSolv.sampling.molecule import System, distances, embed


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    import m15_reference, m15_freeze
    return m15_reference,m15_freeze


@pytest.mark.parametrize('n',[4,8])
def test_counted_objective(n):
    s=VacuumDiol(n)
    x=embed(s.mol,1)
    assert len(s.q)==n+1
    assert s.evaluate(x)==pytest.approx(System(s.mol).evaluate(x),abs=1e-10)
    r=minimize(s,x)
    assert not r.reason and r.converged
    assert r.gradients==r.energies and r.gradients>=r.iterations+2
    assert r.energy==pytest.approx(s.evaluate(r.x),abs=1e-10)
    assert r.residual==pytest.approx(abs(s.evaluate(r.x,True)).max(),abs=1e-10)
    assert r.residual<1e-3
    # The locally converged basin must survive re-optimization by either backend.
    native=s.relax(r.x)
    assert not native.reason and abs(native.energy-r.energy)<1e-6
    failed=minimize(s,x,maxiter=1)
    assert failed.reason=='iterations' and failed.gradients>=2
    x[-1]=x[0]
    bad=minimize(s,x)
    assert bad.reason and bad.gradients==bad.energies==0


def test_distance_bound(modules):
    _,freeze=modules
    s=VacuumDiol(4)
    x=embed(s.mol,1)
    rng=np.random.default_rng(42)
    for mirror in [True,False]:
        ix=freeze.Index(s.path,5,mirror)
        coords=[]
        for i in range(5):
            z=s.rotate(x,rng.uniform(-3,3,5))
            ix.add(z)
            coords.append(z[s.path])
        for scale in [.01,.1,.18,.3]:
            for sign in [-1,1]:
                y=sign*z+rng.normal(scale=scale,size=x.shape)
                d=distances(y[s.path],coords)
                if mirror:d=np.minimum(d,distances(-y[s.path],coords))
                assert ix.find(y)==(d.argmin() if min(d)<=.25 else -1)


def test_langevin_frames(modules):
    reference,_=modules
    s=VacuumDiol(8)
    config=dict(reference.MD,equil=300,stride=50,samples=12)
    a,t=reference.md_frames(s,9110,**config)
    b,_=reference.md_frames(s,9110,**config)
    np.testing.assert_allclose(a,b)
    assert 350<t.mean()<850
    assert all(not s.check(x) for x in a)
    assert np.linalg.norm(a[0]-a[-1])>1
