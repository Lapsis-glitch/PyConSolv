"""Selector and preregistered M2.1 decision checks on synthetic inputs."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import m2_run, m21_run, m21_score
    return m2_run, m21_run, m21_score


def test_selectors(modules):
    old, run, _ = modules
    a = run.Archive.__new__(run.Archive)
    a.x = [None] * 3
    a.best = 0
    a.e = np.array([0., 2., 3.01])
    a.reward = np.array([0., 100., 1e6])
    a.spent = np.zeros(3)
    for arm in run.ARMS:
        assert a.choose(.1, .8, arm) == -1
        assert a.choose(.2, .8, arm) == 1
        assert a.choose(.4, .99999, arm) == 1
    assert [a.choose(.6, .8, k) for k in run.ARMS] == [1, 0, 1]
    for v in np.arange(0, 1, .01):
        assert a.choose(.7, v, "archive") == old.Archive.choose(a, .7, v)
    a.spent[1] = 1e8
    assert a.choose(.7, .8, "archive") == 0


def test_decision(modules):
    _, run, score = modules
    df = pd.DataFrame([dict(seed=i, start=p, arm=k, auc=100., b20000=20)
                       for i in run.SEEDS for p in run.STARTS for k in run.ARMS])
    assert score.decision(df)["verdict"] == "PREFER_ENERGY_AUC"
    full = df.arm == "archive"
    trans = full & (df.start == "trans")
    df.loc[full, "auc"] = 110
    assert score.decision(df)["verdict"] == "KEEP_ARCHIVE"
    df.loc[trans, "auc"] = 99
    assert score.decision(df)["verdict"] == "INCONCLUSIVE"
    df.loc[trans, "auc"] = 110
    df.loc[trans, "b20000"] = 17
    result = score.decision(df)
    assert result["verdict"] == "INCONCLUSIVE"
    assert result["guardrails"][0]["passed"] and not result["guardrails"][1]["passed"]
    df.loc[trans, "auc"] = 0
    with pytest.raises(ValueError):
        score.decision(df)


def test_paired_trajectory_parity(modules, monkeypatch, tmp_path):
    old, run, _ = modules
    monkeypatch.setattr(old, "MASTER", run.MASTER)
    job = ("trans", 999, "archive", run.base(run.VacuumDiol(8)))
    paths = []
    for module in (old, run):
        root = tmp_path / module.__name__
        monkeypatch.setattr(module, "ROOT", root)
        monkeypatch.setattr(module, "LIMIT", 10000)
        (root / "trials").mkdir(parents=True)
        module.run_one(job)
        paths.append(next((root / "trials").glob("*.npz")))
    with np.load(paths[0]) as a, np.load(paths[1]) as b:
        for field in ("parent", "gid", "energy", "novel", "cost", "x", "y"):
            np.testing.assert_array_equal(a[field], b[field])
