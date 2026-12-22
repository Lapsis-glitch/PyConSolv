import json
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolTransforms as tr
from PyConSolv.sampling.molecule import System, reference, embed, label, distances, wrap
from PyConSolv.sampling.modes import (
    stencil,
    rigid,
    generalized,
    curvature,
    transform,
    propose,
)
from tools.benchmark_sampling import checkpoint, validation, trial, system
from tools.analyze_sampling import match, representatives


@pytest.fixture
def sample():
    s = system("hexane")
    return s, reference(s).x


def test_quadratic():
    x = np.arange(6.0).reshape(2, 3)
    H = np.eye(6) + np.ones((6, 6))
    grad = lambda x: (H @ x.ravel()).reshape(x.shape)
    np.testing.assert_allclose(stencil(grad, x), H)
    np.testing.assert_allclose(stencil(lambda x: -grad(x), x, forces=True), H)
    with pytest.raises(ValueError):
        stencil(grad, x, 0)


def test_import(sample):
    s, x = sample
    H = np.eye(x.size)
    for unit, factor in [
        ("kJ/mol/nm2", 418.4),
        ("Eh/bohr2", 0.52917721**2 / 627.50947),
    ]:
        c = curvature(s, x, H * factor, geometry=x, atom_map=s.map, units=unit)
        np.testing.assert_allclose(c.H, H, rtol=1e-7)
    for bad in [
        dict(weighted=True),
        dict(units="unknown"),
        dict(geometry=x + 1),
        dict(atom_map=s.map[::-1]),
        dict(H=H[:-1]),
        dict(H=H * np.nan),
        dict(H=H + np.triu(H + 1)),
    ]:
        with pytest.raises(ValueError):
            curvature(s, x, **{**dict(H=H, geometry=x, atom_map=s.map), **bad})


def test_modes(sample):
    s, x = sample
    c = curvature(s, x)
    q, b = rigid(x, s.mass)
    assert q.shape[1] == 6
    assert rigid(np.eye(3)[:2], np.ones(2))[0].shape[1] == 5
    w = np.repeat(s.mass, 3)
    l, u = c.cart
    np.testing.assert_allclose(u.T @ (w[:, None] * u), np.eye(len(l)), atol=1e-10)
    np.testing.assert_allclose(q.T @ (np.sqrt(w)[:, None] * u), 0, atol=1e-10)
    np.testing.assert_allclose(b.T @ (c.H @ u - w[:, None] * u * l), 0, atol=1e-9)
    l, v = c.torsion
    np.testing.assert_allclose(c.K @ v, (c.G @ v) * l, atol=1e-10)
    np.testing.assert_allclose(v.T @ c.G @ v, np.eye(3), atol=1e-10)
    A = transform(c.torsion)
    np.testing.assert_allclose(A @ A.T, np.linalg.inv(c.K))
    assert transform(c.torsion, soft=True).shape == (3, 2)
    assert len(generalized(np.eye(2), np.ones((2, 2)))[0]) == 1
    with pytest.raises(ValueError):
        transform((np.array([-1.0, 1]), np.eye(2)))
    assert transform((np.array([0.0, 0.1]), np.eye(2)), floor=1)[1, 0] == 1


@pytest.mark.parametrize("name", ["butane", "hexane", "octane"])
def test_mmff(name):
    s = system(name)
    r = reference(s)
    assert r.residual < 1e-4
    v = validation(s, r)
    assert v["step_change"] < 1e-6 and v["asymmetry"] < 1e-6
    assert max(v["relative_errors"].values()) < 1e-4


def test_moves(sample):
    s, x = sample
    a = np.array([0.5, -1.0, 7.0])
    y = s.rotate(x, a)
    np.testing.assert_allclose(wrap(s.angles(y) - s.angles(x) - a), 0, atol=1e-10)
    np.testing.assert_allclose(s.rotate(x, a + 2 * np.pi), y, atol=1e-10)
    for i, j, _ in s.bonds:
        assert np.linalg.norm(x[i] - x[j]) == pytest.approx(np.linalg.norm(y[i] - y[j]))
    c = s.at(y)
    rev = [tr.GetDihedralRad(c.GetConformer(), *q[::-1]) for q in reversed(s.q)]
    np.testing.assert_allclose(rev, s.angles(y)[::-1])
    assert label(np.array(rev)) == label(s.angles(y))
    assert label(np.array([0.0]))[1]
    d = propose(
        s,
        x,
        "cart",
        np.random.default_rng(42),
        transform(curvature(s, x).cart),
        scale=2,
    )
    assert d.clipped and np.linalg.norm(d.x - x, axis=1).max() == pytest.approx(1)
    assert s.relax(y, steps=0).reason == "iterations"


def test_identity(sample):
    s, x = sample
    y = s.rotate(x, [2, 0, 0])[:6]
    copy = y.copy()
    mirror = y * [-1, 1, 1]
    a, b = distances(y, [y[::-1] + 3, mirror])
    assert a < 1e-9 and b > 0.25
    np.testing.assert_array_equal(y, copy)
    assert match(np.array([[0.1, 0.2]]), 0.25) == 1
    assert representatives(np.zeros((2, 2)), [1, 0], 0.25) == [1]


def test_invalid(sample):
    s, x = sample
    with pytest.raises(ValueError):
        s.at(x * np.nan)
    with pytest.raises(ValueError):
        System(Chem.MolFromSmiles("CC"))
    with pytest.raises(ValueError, match="unsupported"):
        System(Chem.MolFromSmiles("[U]"))
    y = x.copy()
    y[-1] = y[0]
    assert s.check(y)
    m = System(Chem.AddHs(Chem.MolFromSmiles("F[C@H](Cl)Br")))
    z = embed(m.mol, 1)
    assert not m.check(z) and m.check(-z) == "stereo"
    assert propose(m, z, "uniform", np.random.default_rng()).reason == "no_rotors"


def test_resume(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.benchmark_sampling.TIMES", [0.0])
    monkeypatch.setattr("PyConSolv.sampling.modes.embed", lambda *args: None)
    rows = trial("butane", 11, "etkdg", 4)
    assert [r["reason"] for r in rows] == ["embedding"] * 4
    path = tmp_path / "seed.json"
    checkpoint(path, lambda: rows)
    assert checkpoint(path, lambda: pytest.fail("repeated trial")) == json.loads(
        json.dumps(rows)
    )
    a, b = [trial("hexane", 41, "full", 4) for _ in range(2)]
    assert [r["x"] for r in a] == [r["x"] for r in b]
