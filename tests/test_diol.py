"""Regression checks for the explicit-OH diol benchmark."""
from pathlib import Path

import numpy as np
import pytest
from PyConSolv.sampling.molecule import distances, wrap
from PyConSolv.sampling.modes import curvature


@pytest.fixture
def model(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    import diol
    return diol


def test_explicit_oh_and_reversal(model):
    s = model.diol()
    x = model.start(s, np.full(5, np.pi))
    delta = np.array([1.8, 0, 0, 0, -0.5])
    y = s.rotate(x, delta)
    np.testing.assert_allclose(wrap(s.angles(y) - s.angles(x) - delta), 0, atol=1e-10)
    assert distances(y[:6], [x[:6]])[0] < 1e-8
    assert distances(y[s.path], [x[s.path]])[0] > .25
    assert distances(y[s.path], [y[s.path][::-1]])[0] < 1e-8


def test_folded_stationarity_and_fresh_field(model):
    s = model.diol()
    x = model.start(s, np.deg2rad([-60,60,-60,60,180]))
    r = s.relax(x)
    assert not r.reason and model.describe(s,r)['contact']
    final = s.relax(r.x)
    assert final.energy == pytest.approx(s.evaluate(final.x), abs=1e-10)
    assert final.residual == pytest.approx(np.max(abs(s.evaluate(final.x,True))), abs=1e-10)
    v = model.validation(s,final)
    assert min(v['cart'])>0 and max(v['relative_errors'].values())<1e-4


def test_correlation_ablation(model):
    s = model.diol()
    x = s.relax(model.start(s,np.deg2rad([-60,60,-60,60,180]))).x
    K = curvature(s,x).K
    full = model.factor(K,'full')
    diag = model.factor(K,'diagonal')
    np.testing.assert_allclose(full,full.T,atol=1e-12)
    np.testing.assert_allclose(full@full.T,np.linalg.inv(K),atol=1e-12)
    np.testing.assert_allclose(np.diag(full@full.T),np.diag(diag@diag.T))
    assert np.count_nonzero(diag)==5
    with pytest.raises(ValueError):
        model.factor(-K,'full')
