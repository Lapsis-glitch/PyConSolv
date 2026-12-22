"""Numerical and pairing checks for the diol amplitude experiment."""
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from PyConSolv.sampling.molecule import TARGETS, wrap


@pytest.fixture
def model(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    import diol_amplitude
    return diol_amplitude


@pytest.mark.parametrize('degrees', [[180]*5, [-65,77,-75,72,172]])
def test_matched_moments(model, degrees):
    angles = np.deg2rad(degrees)
    for bb in ('low', 'high'):
        for oh in ('low', 'high'):
            target, scale, _ = model.settings(angles, 'continuous', bb, oh)
            expected, delta, prob = model.settings(angles, 'discrete', bb, oh)
            np.testing.assert_allclose(expected, target)
            np.testing.assert_allclose(prob.sum(axis=1), 1)
            np.testing.assert_allclose((delta**2 * prob).sum(axis=1), target**2)
            for sigma, rms in zip(scale, target):
                # Integrate the wrapped density directly, independent of the series.
                def integrand(x):
                    z = (x + 2*np.pi*np.arange(-6,7)) / sigma
                    return x*x * np.exp(-z*z/2).sum() / (sigma*np.sqrt(2*np.pi))
                assert quad(integrand, -np.pi, np.pi)[0] == pytest.approx(rms**2, abs=1e-10)
            if bb == oh == 'high':
                np.testing.assert_allclose(prob, 1/3)


@pytest.mark.parametrize('family', ['continuous','discrete'])
def test_factor_isolation(model, family):
    angles = np.deg2rad([-65,77,-75,72,172])
    z = np.random.default_rng(42).standard_normal(5)
    def draw(bb, oh):
        return model.draw(model.settings(angles, family, bb, oh), z)
    a = draw('low','low')
    np.testing.assert_array_equal(a[1:4],draw('low','high')[1:4])
    np.testing.assert_array_equal(a[[0,4]],draw('high','low')[[0,4]])
    if family == 'discrete':
        for y in [a,draw('high','high')]:
            assert np.all(np.min(abs(wrap((angles+y)[:,None]-TARGETS)),axis=1)<1e-10)
