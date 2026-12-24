import json
import numpy as np
import pytest
from PyConSolv.ensemble import Options, run
from PyConSolv.ensemble.adaptive import batches
from PyConSolv.ensemble.flow import fit_sample, _init, _grads_numpy, _forward
from PyConSolv.ensemble.search import load_molecule


def test_seam():
    x = fit_sample([[np.pi - 0.01], [0]], 200, 4, weights=[1, 0])
    assert np.cos(x).mean() < -0.95
    assert x.shape == (200, 1) and np.all(abs(x) <= np.pi)
    np.testing.assert_array_equal(x, fit_sample([[np.pi - 0.01], [0]], 200, 4, weights=[1, 0]))


def test_gradient():
    rng = np.random.default_rng(42)
    p = _init(rng, 3)
    x = rng.normal(size=(8, 7))
    y = rng.normal(size=(8, 3))

    def loss():
        return np.mean((_forward(p, x)[0] - y) ** 2)

    for param, grad in zip(p, _grads_numpy(p, x, y)):
        original = param.flat[0]
        param.flat[0] = original + 1e-6
        higher = loss()
        param.flat[0] = original - 1e-6
        lower = loss()
        param.flat[0] = original
        assert grad.flat[0] == pytest.approx((higher - lower) / 2e-6, abs=1e-8)


@pytest.mark.parametrize(
    "a,w", [([], None), ([[np.nan]], None), ([[0]], [-1]), ([[0]], [0]), ([[0]], [1, 1])]
)
def test_bad_training(a, w):
    with pytest.raises(ValueError):
        fit_sample(a, 1, 1, weights=w)


@pytest.mark.parametrize(
    "policy", ["mixture", "flow", "shuffled", "harmonic", "marginal", "resample"]
)
def test_online(tmp_path, policy):
    opt = Options(smiles="OCCCO", attempts=60, policy=policy)
    result = run(tmp_path, opt)
    records = tmp_path / "records"
    assert (records / "model-000001.json").is_file()
    assert any(json.loads(p.read_text())["proposal"] == policy for p in records.glob("mmff-*.json"))
    assert run(tmp_path, opt) == result


def test_adaptation():
    class System:
        identity_atoms = [0, 1]

    groups = [dict(energy=i * 0.1, x=[[0, 0, 0], [i, 0, 0]], id=i) for i in range(13)]
    calls = []

    def evaluate(batch):
        calls.append(len(batch))
        return [
            dict(id=r["id"], energy=-500 + r["id"]) if r["id"] else dict(id=0, error="fail")
            for r in batch
        ]

    rows = batches(groups, System(), 10, evaluate)
    assert calls == [4, 3, 3] and len({r["id"] for r in rows}) == 10
    assert rows[0]["id"] == 0


def test_sulfone():
    assert load_molecule(Options(smiles="CS(=O)(=O)CCCO"))
    with pytest.raises(ValueError):
        load_molecule(Options(smiles="CC=C=CC"))
    with pytest.raises(ValueError):
        Options(smiles="CC", adaptive=True).validate()


@pytest.mark.parametrize("merge", [False, True])
def test_distance_rejection_preserves_membership(merge):
    from PyConSolv.ensemble.search import Identity, Organic, grouped, proposals

    opt = Options(smiles="OCCCCO", attempts=60)
    mol = load_molecule(opt)
    identity = Identity(mol, merge_mirrors=merge)
    rows = list(
        proposals(Organic(mol), identity, opt, lambda tag, meta, f: dict(id=tag, **meta, **f()))
    )
    exact = []
    for row in sorted([r for r in rows if "energy" in r], key=lambda r: (r["energy"], r["id"])):
        for rep in exact:
            if identity.equivalent(rep["x"], row["x"]):
                rep["members"].append(row["id"])
                break
        else:
            exact.append(dict(row, members=[row["id"]]))
    assert grouped(rows, identity) == exact


def test_fast_filter_keeps_equivalent_structures():
    """It was off for molecules with many equivalent numberings, which made long searches slow."""
    from PyConSolv.ensemble.identity import DistanceIndex
    from PyConSolv.ensemble.search import Identity, Organic

    mol = load_molecule(Options(smiles="OCC(CO)(CO)COCC(CO)(CO)CO"))
    system, identity, rng = Organic(mol), Identity(mol, merge_mirrors=True), np.random.default_rng(5)
    assert len(identity._maps) == 72
    index, known, orders, found = DistanceIndex(identity), [], identity.orders(identity._keep), []
    for seed in range(12):
        known.append(np.asarray(system.embed(seed + 1)))
        index.add(known[-1])
    for x in known:
        for noise in (0.0, 0.08, 0.13, 0.17, 0.25):
            order, sign = orders[rng.integers(len(orders))]
            turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            y = sign * np.linalg.det(turn) * x[order] @ turn + 3 + rng.normal(0, noise, x.shape)
            near = index.candidates(y, len(known)).tolist()
            same = [k for k, other in enumerate(known) if identity.equivalent(other, y)]
            assert set(same) <= set(near)
            found.append((len(same), len(near)))
    same, near = np.sum(found, axis=0)
    assert 24 <= same < len(found) and near < 2 * same
    index.add(known[3], 0)
    assert 0 in index.candidates(known[3], len(known)) and index.size == len(known)


@pytest.mark.parametrize("direct", [False, True])
def test_marginal_target(direct):
    from PyConSolv.ensemble.flow import marginal_sample

    a = np.array([[3.12, 1.3], [-3.12, -0.1], [2.6, 0.8]])
    y = marginal_sample(a, 5000, 83, direct=direct)
    assert np.abs(y).max() <= np.pi
    for k in (1, 2, 3):
        moment = 0.95 * np.exp(-0.5 * (k * np.pi / 6) ** 2) * np.exp(1j * k * a).mean(0)
        np.testing.assert_allclose(np.exp(1j * k * y).mean(0), moment, atol=0.035)
