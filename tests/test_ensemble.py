"""Local workflow and chemistry tests. No optional binary is required."""

import json
from pathlib import Path
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from PyConSolv.ensemble import Options, run
from PyConSolv.ensemble.__main__ import main
from PyConSolv.ensemble.identity import Identity
from PyConSolv.ensemble.search import load_molecule, Organic, grouped, promote
from PyConSolv.ensemble import backends


def setup(smiles):
    mol = load_molecule(Options(smiles=smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=182) == 0
    return mol, mol.GetConformer().GetPositions()


def test_identity():
    mol, x = setup("OCCCCO")
    iden = Identity(mol)
    assert iden.equivalent(x, x @ np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]]) + 3)
    y = x.copy()
    y[iden._keep] = y[np.array(iden._keep)[iden._maps[-1]]]
    assert len(iden._maps) == 2 and iden.equivalent(x, y)
    assert Identity(mol, merge_mirrors=True).equivalent(x, -x)
    with pytest.raises(RuntimeError, match="symmetry"):
        Identity(mol, max_maps=1)
    with pytest.raises(ValueError):
        iden.equivalent(x, x[:2])
    mol, x = setup("O" + "C" * 15)
    s = Organic(mol)
    y = s.rotate(x, [0] * (len(s.q) - 1) + [np.pi])
    assert not Identity(mol, rmsd=1).equivalent(x, y)


@pytest.mark.parametrize("smiles", ["C[C@@H](F)Cl", "C/C=C/C"])
def test_preserve_stereo(smiles):
    mol, x = setup(smiles)
    s = Organic(mol)
    assert not s.validated(x)
    if "@" in smiles:
        with pytest.raises(ValueError):
            Identity(mol, merge_mirrors=True)
        assert s.check(-x) == "stereo"
    else:
        assert s.check(s.at(x).GetConformer().GetPositions()) == ""
        m = s.at(x)
        AllChem.SetDihedralDeg(m.GetConformer(), 0, 1, 2, 3, 0.0)
        assert s.check(m.GetConformer().GetPositions()) == "double_bond_stereo"


@pytest.mark.parametrize(
    "smiles", ["CC(O)F", "C[CH2]", "CC.CC", "C[NH3+]", "[13CH3]C", "[Fe]", "C/C=C/C=C(C)O"]
)
def test_reject_unsupported_chemistry(smiles, tmp_path):
    with pytest.raises(ValueError):
        run(tmp_path, Options(smiles=smiles, attempts=1))


def test_replay_and_output(tmp_path):
    cfg = Options(smiles="OCCO", attempts=18, seed=713)
    a = run(tmp_path, cfg)
    assert a["complete"] and a["stages"][0]["distinct"] > 1
    assert a == run(tmp_path, cfg)
    mols = list(Chem.SDMolSupplier(str(tmp_path / "mmff.sdf"), removeHs=False))
    assert mols[0].GetProp("relative_kcal_mol") == "0.0"
    assert mols[0].GetNumAtoms() == 10
    assert len(mols) == a["stages"][0]["distinct"]
    before = json.loads((tmp_path / "mmff.json").read_text())
    (tmp_path / "records/mmff-000013.json").unlink()
    run(tmp_path, cfg)
    after = json.loads((tmp_path / "mmff.json").read_text())
    assert [(r["members"], r["energy"]) for r in after] == [
        (r["members"], r["energy"]) for r in before
    ]
    with pytest.raises(ValueError, match="changed"):
        run(tmp_path, Options(smiles="CO"))
    f = tmp_path / "one.sdf"
    Chem.MolToMolFile(mols[0], str(f))
    assert run(tmp_path / "again", Options(sdf=str(f), attempts=2))["complete"]


def test_missing_backend(tmp_path):
    with pytest.raises(ValueError, match="Missing executable"):
        run(tmp_path, Options(smiles="CCO", refine="gfn2", xtb="/path/that/is/missing"))
    with pytest.raises(ValueError, match="only supports gas"):
        run(tmp_path, Options(smiles="CCO", refine="gxtb", solvent="water"))
    with pytest.raises(ValueError, match="require"):
        Options(solvent="water").validate()


def test_isolated_failures_and_lineage(tmp_path, monkeypatch):
    def describe(m, o, e):
        return dict(method=m, solvent=o.solvent)

    def optimize(folder, info, elements, x, timeout):
        if folder.parent.name == "gfn2-000000":
            raise RuntimeError("deliberate failure")
        return dict(x=x, energy=-25, lowest_cm=55)

    monkeypatch.setattr(backends, "describe", describe)
    monkeypatch.setattr(backends, "optimize", optimize)
    cfg = Options(smiles="OCCO", attempts=20, refine="gfn2", limit=3, rescue=2, dft=1, workers=2)
    a = run(tmp_path, cfg)
    assert a["complete"] and a["final_sdf"] == "orca.sdf"
    assert [s["attempts"] for s in a["stages"]] == [20, 5, 1]
    assert len(a["stages"][1]["failures"]) == 1
    record = json.loads((tmp_path / "records/gfn2-000004.json").read_text())
    assert record["rescue"] and record["parent"].startswith("mmff-")
    assert run(tmp_path, cfg) == a


def test_reject_unverified_saddle(tmp_path):
    (tmp_path / "job.xyz").write_text("3\n\nO 0 0 0\nH .94 0 0\nH 0 .94 0\n")
    log = "THE OPTIMIZATION HAS CONVERGED\nORCA TERMINATED NORMALLY\nFINAL SINGLE POINT ENERGY -76.2\n"
    log += "\n".join(f"{i}: {a} cm**-1" for i, a in enumerate([0] * 6 + [-200, 300, 600]))
    info = dict(method="orca", solvent="gas")
    with pytest.raises(ValueError, match="Nonpositive"):
        backends.parse(tmp_path, info, ["O", "H", "H"], log)
    with pytest.raises(ValueError, match="order"):
        backends.parse(tmp_path, info, ["H", "O", "H"], log)
    assert (
        backends.parse(tmp_path, info, ["O", "H", "H"], log.replace("-200", "200"))["lowest_cm"]
        == 200
    )


def test_cli(tmp_path):
    assert main(["--smiles", "CCO", "--attempts", "4", "--output", str(tmp_path)]) == 0
    with pytest.raises(SystemExit):
        main(["--smiles", "CCO", "--attempts", "0", "--output", str(tmp_path)])


def test_axial_and_ring_guard(tmp_path):
    with pytest.raises(ValueError, match="Biaryl"):
        load_molecule(Options(smiles="Oc1ccc2ccccc2c1-c1c(O)ccc2ccccc12"))
    with pytest.raises(ValueError, match="acyclic"):
        load_molecule(Options(smiles="C1CCCCC1", merge_mirrors=True))
    m, x = setup("CCCC")
    s = Organic(m)
    y = s.rotate(x, [np.pi / 3 - s.angles(x)[0]])
    z = s.rotate(x, [np.pi - s.angles(x)[0]])
    assert not Identity(m).equivalent(y, -y)
    assert Identity(m, merge_mirrors=True).equivalent(y, -y)
    assert not Identity(m, merge_mirrors=True).equivalent(y, z)


def test_retry_and_source_restart(tmp_path, monkeypatch):
    attempted = []

    def optimize(folder, info, elements, x, timeout):
        attempted.append((folder, x))
        if len(attempted) == 1:
            raise RuntimeError("interrupted")
        return dict(x=(np.array(x) + 0.1).tolist(), energy=-200, lowest_cm=20)

    monkeypatch.setattr(backends, "describe", lambda m, o, e: dict(method=m, solvent="gas"))
    monkeypatch.setattr(backends, "optimize", optimize)
    cfg = Options(
        smiles="CCO", refine="gfn2", attempts=8, dft=1, limit=1, retries=1, dft_start="source"
    )
    run(tmp_path, cfg)
    assert len(attempted) == 3 and attempted[0][0] != attempted[1][0]
    assert attempted[0][1] == attempted[-1][1]
    result = json.loads((tmp_path / "records/orca-000000.json").read_text())
    assert result["geometry_source"].startswith("mmff-")
    assert result["parent"].startswith("gfn2-")
    assert run(tmp_path, cfg)["complete"] and len(attempted) == 3


def test_new_bond_guard():
    mol, x = setup("CCCCCC")
    s = Organic(mol)
    x[-1] = x[0] + np.array([0.5, 0, 0])
    assert s.validated(x) in ("new_bond", "bond", "clash")


def test_clustering_member_count_and_order():
    mol, x = setup("CCO")
    rows = [
        dict(x=x, id="old", energy=-2.0),
        dict(x=x, id="better", energy=-3.0),
        dict(error="skip", id="failed"),
    ]
    groups = grouped(rows, Identity(mol))
    assert len(groups) == 1 and groups[0]["members"] == ["better", "old"]


def test_external_proposals_and_checkpoint_integrity(tmp_path):
    mol, _ = setup("OCCO")
    proposals = tmp_path / "generated.sdf"
    with Chem.SDWriter(str(proposals)) as writer:
        writer.write(mol)
        writer.write(mol)
    options = Options(smiles="OCCO", proposals_sdf=str(proposals), attempts=2)
    folder = tmp_path / "experiment"
    out = run(folder, options)
    assert out["stages"][0]["distinct"] == 1
    path = folder / "records/mmff-000000.json"
    rec = json.loads(path.read_text())
    assert rec["proposal"] == "external"
    rec["energy"] += 0.1
    path.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="Damaged"):
        run(folder, options)
    with pytest.raises(ValueError, match="indexed graph"):
        run(tmp_path / "bad", Options(smiles="COCC", proposals_sdf=str(proposals), attempts=2))


def test_identity_rejects_enantiomer_even_with_large_threshold():
    m, x = setup("C[C@H](O)F")
    assert not Identity(m, rmsd=20).equivalent(x, -x)


def test_direct_grid_is_additive(tmp_path, monkeypatch):
    def optimize(folder, info, elements, x, timeout):
        return dict(x=x, energy=-100.0, lowest_cm=40)

    monkeypatch.setattr(backends, "describe", lambda m, o, e: dict(method=m, solvent=o.solvent))
    monkeypatch.setattr(backends, "optimize", optimize)
    cfg = Options(smiles="OCCO", refine="gfn2", limit=1, attempts=8, direct_grid=50, dft=1)
    result = run(tmp_path, cfg)
    grid = [json.loads(p.read_text()) for p in (tmp_path / "records").glob("grid-*.json")]
    assert len({tuple(row["digits"]) for row in grid}) == 27
    assert result["stages"][1]["attempts"] == 28
    assert result["stages"][1]["direct_grid_attempts"] == 27
    assert result["stages"][2]["attempts"] == 1
    assert run(tmp_path, cfg) == result
    with pytest.raises(ValueError, match="gfn2"):
        Options(refine="gxtb", direct_grid=1).validate()
