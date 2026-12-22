"""Numerical, bookkeeping, and decision-rule tests using synthetic data."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    import m2_run, m2_score
    return m2_run,m2_score


def test_log_area(modules):
    _,score=modules
    assert score.area([])==0
    assert score.area([100,10000,100000,1000000,2000000])==pytest.approx(2.5)


def test_decision(modules):
    run,score=modules
    def results(ratio,early=100):
        return pd.DataFrame([dict(seed=i,start=p,arm=a,
                            auc=100*(ratio if a=='archive' else 1),
                            b20000=early if a=='archive' else 100,near=10)
                            for i in run.SEEDS for p in run.STARTS for a in run.ARMS])
    assert score.decision(results(1.20))['verdict']=='GO'
    assert score.decision(results(1.02))['verdict']=='STOP'
    assert score.decision(results(1.20,75))['verdict']=='INCONCLUSIVE_DEMOTE'
    one_strong=results(1.2)
    one_strong.loc[one_strong.arm=='portfolio','auc']=120
    assert score.decision(one_strong)['verdict']=='STOP'
    zero=results(1.2)
    zero.loc[0,'auc']=0
    with pytest.raises(ValueError):
        score.decision(zero)


def test_reference_free_archive(modules):
    run,_=modules
    s=run.VacuumDiol(8)
    x=run.base(s)
    r=run.relax(s,x)
    archive=run.Archive(s,r)
    assert archive.choose(.19,.5)==-1
    assert archive.choose(.20,.5)==0
    assert archive.choose(.4,.99)==0
    assert archive.admit(r)==(0,False)
    archive.update(0,True,500)
    archive.update(0,False,100)
    assert archive.reward[0]==.9 and archive.spent[0]==550
    y=x.copy()
    y[0]=y[-1]
    bad=run.relax(s,y)
    assert bad.reason and run.charge(bad)>0


def test_optimizer_parity(modules):
    from PyConSolv.sampling.counted import minimize
    run,_=modules
    s=run.VacuumDiol(8)
    x=run.embed(s.mol,10801)
    a=run.relax(s,x)
    b=minimize(s,x)
    assert a.reason==b.reason==''
    np.testing.assert_array_equal(a.x,b.x)
    assert a.gradients==b.gradients==a.energies
    failed=run.relax(s,x,limit=1)
    assert not failed.converged and failed.reason=='iterations'
    assert run.charge(failed)>failed.gradients>1


def test_budget_and_checkpoint(modules,monkeypatch,tmp_path):
    run,_=modules
    monkeypatch.setattr(run,'ROOT',tmp_path)
    monkeypatch.setattr(run,'LIMIT',2500)
    (tmp_path/'trials').mkdir()
    s=run.VacuumDiol(8)
    job=('trans',0,'archive',run.base(s))
    run.run_one(job)
    f=next((tmp_path/'trials').glob('*.npz'))
    with np.load(f) as a:
        assert a['cost'][-2]<2500<=a['cost'][-1]
        assert np.all(np.diff(a['cost'])>0)
        assert np.all(a['gradients']==a['energies'])
    before=f.stat().st_mtime_ns
    run.run_one(job)
    assert f.stat().st_mtime_ns==before
