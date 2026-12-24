"""Local workflow and chemistry tests. No optional binary is required."""

import json
import sys
from pathlib import Path
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from PyConSolv.ensemble import Options, run
from PyConSolv.ensemble.__main__ import main
from PyConSolv.ensemble.identity import Identity
from PyConSolv.ensemble.search import diastereomers, load_molecule, Organic, grouped, promote
from PyConSolv.ensemble import backends
from PyConSolv.sampling.molecule import wrap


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


MIRRORED = {
    "OC1CCCCC1": True,
    "OC/C=C/CO": True,
    "C[C@H]1CC[C@@H](O)CC1": True,  # cis, achiral although both ring atoms carry tags
    "OC(=O)[C@H](O)[C@H](O)C(=O)O": True,  # meso, R and S centres
    "OC[C@@H](O)[C@H](O)[C@@H](O)CO": True,
    "OC(=O)[C@H](O)[C@@H](O)C(=O)O": False,  # both centres R or both S
    "N[C@@H](C)CO": False,
    "C[S@](=O)CCO": False,
    "C[C@@H]1CCCC[C@H]1O": False,
}


@pytest.mark.parametrize("smiles", MIRRORED)
def test_mirror_images_of_achiral_molecules_are_merged(smiles):
    mol = load_molecule(Options(smiles=smiles))
    s = Organic(mol)
    merged, separate = Identity(mol, merge_mirrors=True), Identity(mol)
    assert merged.merges_mirrors == MIRRORED[smiles] and not separate.merges_mirrors
    chiral_shapes = 0
    for k in AllChem.EmbedMultipleConfs(mol, 12, randomSeed=5):
        x = mol.GetConformer(k).GetPositions()
        if not merged.merges_mirrors:
            continue
        # Reflect, then exchange atoms so that every stereocentre is as specified again.
        keep = np.array(merged._keep)
        full = np.arange(len(x))
        full[keep] = keep[merged._improper[0]]
        for a, hydrogens in merged._dropped.items():
            full[hydrogens] = merged._dropped[int(full[a])]
        y = np.empty_like(x)
        y[full] = -x
        assert s.check(y) in ("", "stereo")  # prochiral H may be exchanged
        assert merged.equivalent(x, y) and merged.equivalent(y, x)
        chiral_shapes += not separate.equivalent(x, y)
        assert merged.degeneracy(x) == merged.degeneracy(y)
    assert chiral_shapes > 0 or not MIRRORED[smiles]


def test_degeneracy():
    mol, x = setup("CCCC")
    s, iden = Organic(mol), Identity(mol, merge_mirrors=True)
    trans, gauche = (s.rotate(x, [a - s.angles(x)[0]]) for a in (np.pi, np.pi / 3))
    # Relative to trans, gauche counts twice. Both keep the exchange of the two ends.
    assert (iden.degeneracy(trans), iden.degeneracy(gauche)) == (1, 2)
    mol, x = setup("OCCO")
    s, iden = Organic(mol), Identity(mol, merge_mirrors=True)
    r = np.radians
    symmetric, plain = (
        s.rotate(x, wrap(r(a) - s.angles(x))) for a in ([180, 180, 180], [60, 180, 60])
    )
    assert iden.degeneracy(symmetric) == 1 and iden.degeneracy(plain) == 4


@pytest.mark.parametrize(
    "smiles, group",
    [
        ("O=[N+]([O-])CCCO", "[O;D1]~[N+]"),
        ("[NH3+]CCC(=O)[O-]", "[O;D1]~C"),
        ("[NH3+]CCS(=O)(=O)[O-]", "[O;D1]~S"),
        ("NC(=[NH2+])NCC(=O)[O-]", "[N;H2]~C"),
    ],
)
def test_resonance_equivalent_atoms_are_exchangeable(smiles, group):
    mol, x = setup(smiles)
    first, *others = [m[0] for m in mol.GetSubstructMatches(Chem.MolFromSmarts(group))]
    iden = Identity(mol)
    assert others
    for other in others:
        y, order = x.copy(), np.arange(len(x))
        pairs = [(first, other)]
        for a, b in zip(*(mol.GetAtomWithIdx(i).GetNeighbors() for i in (first, other))):
            if a.GetAtomicNum() == b.GetAtomicNum() == 1:
                pairs.append((a.GetIdx(), b.GetIdx()))
        for a, b in pairs:
            order[[a, b]] = b, a
        y = x[order]
        assert iden.equivalent(x, y)
    # An acid keeps two different oxygens.
    acid = Identity(load_molecule(Options(smiles="CC(=O)O")))
    assert len(acid._maps) == 1


@pytest.mark.parametrize(
    "smiles, closed",
    [
        ("CC1CCC(O)CC1", False),
        ("C[C@H]1CC[C@@H](O)CC1", True),
        ("OC[C@@H](O)C(O)[C@H](O)CO", True),  # the middle centre is not stereogenic
        ("OCC(O)C(O)C(O)CO", False),
        ("[N-]=[N+]=NCCO", True),
        ("CCC(C)=N", False),
        ("[H]/N=C(/C)CC", True),
        ("CC(C)=N", True),
        ("CC(CC)=NO", False),
        ("CC=CC", False),
        ("CS(=O)CCO", False),
        ("CN1CC1CO", False),
        ("C1CCC2CCCCC2C1", False),
        ("C1CC2CCC1C2", True),  # only one arrangement of the bridgeheads can be built
        ("C1CCCC=CCC1", False),
        ("C1CCC=CC1", True),
    ],
)
def test_open_stereo_is_refused(smiles, closed):
    if closed:
        load_molecule(Options(smiles=smiles))
    else:
        with pytest.raises(ValueError, match="stereocentres"):
            load_molecule(Options(smiles=smiles))


@pytest.mark.parametrize(
    "smiles, number",
    [
        ("C[C@H](O)C=C1CCC(C)CC1", 2),  # the axis of the double bond is a second stereo element
        ("C[C@H](O)CN=C1CCC(C)CC1", 2),
        ("CC1CCC(=C2CCC(C)CC2)CC1", 2),
        ("C[C@H](O)CC1CC2(C1)CC(C)C2", 2),
        ("OCC=C1CCC(C)CC1", 1),  # only two mirror images
        ("OC1CCC2(CC1)CCC(C)CC2", 1),
        ("C[C@H](O)C=C1CCCCC1", 1),
        ("C[C@H]1CC[C@H](CO)CC1", 1),
        ("CS(=O)(=NCCO)C1CCCC1", 1),
        ("CN(CC)C1CCCCC1", 1),
    ],
)
def test_stereo_elements_unknown_to_rdkit(smiles, number):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert diastereomers(mol) == number
    if number > 1:
        with pytest.raises(ValueError, match="several diastereomers"):
            load_molecule(Options(smiles=smiles))


def test_trivalent_phosphorus_stereocentres_are_refused():
    with pytest.raises(ValueError, match="phosphorus"):
        load_molecule(Options(smiles="CC[P@](C)CCO"))


def test_nitrogen_stereocentres_in_small_rings_are_refused():
    with pytest.raises(ValueError, match="three-membered"):
        load_molecule(Options(smiles="C[N@]1C[C@H]1CO"))


@pytest.mark.parametrize("smiles", ["C[C@@H](F)Cl", "C/C=C/C"])
def test_preserve_stereo(smiles):
    mol, x = setup(smiles)
    s = Organic(mol)
    assert not s.validated(x)
    if "@" in smiles:
        # The mirror image of a chiral molecule is another compound.
        assert not Identity(mol, merge_mirrors=True).merges_mirrors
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
    # The crashed job is tried again on resume, so only its timing may differ.
    b = run(tmp_path, cfg)
    for s, t in zip(a["stages"], b["stages"], strict=True):
        assert abs(s.pop("summed_seconds") - t.pop("summed_seconds")) < 5
    assert a == b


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


def test_dft_without_frequencies(tmp_path, monkeypatch):
    """A program that writes what ORCA would write after an optimization alone."""
    program = tmp_path / "orca"
    program.write_text(
        "#!/bin/sh\ncp job.inp seen.inp\nsed 1,2d input.xyz > atoms\n"
        "(wc -l < atoms; echo; cat atoms) > job.xyz\n"
        "echo 'THE OPTIMIZATION HAS CONVERGED'\necho 'FINAL SINGLE POINT ENERGY -155.0'\n"
        "echo 'ORCA TERMINATED NORMALLY'\n"
    )
    program.chmod(0o755)
    arguments = ["--smiles", "CCO", "--attempts", "4", "--dft", "1", "--orca", str(program)]
    fast = [*arguments, "--no-dft-frequencies", "--dft-cores", "4"]
    assert main([*fast, "--output", str(tmp_path / "fast")]) == 0
    seen = next((tmp_path / "fast").rglob("seen.inp")).read_text()
    assert "Freq" not in seen and "%pal nprocs 4 end" in seen
    # By default, frequencies are expected and missing here.
    with pytest.raises(SystemExit):
        main([*arguments, "--output", str(tmp_path / "full")])
    seen = next((tmp_path / "full").rglob("seen.inp")).read_text()
    assert "TightOpt Freq" in seen and "%pal" not in seen
    for wrong in (dict(dft_cores=4), dict(dft_frequencies=False), dict(dft=1, dft_cores=0)):
        with pytest.raises(ValueError, match="dft"):
            Options(smiles="CCO", **wrong).validate()


def test_cli(tmp_path):
    assert main(["--smiles", "CCO", "--attempts", "4", "--output", str(tmp_path)]) == 0
    with pytest.raises(SystemExit):
        main(["--smiles", "CCO", "--attempts", "0", "--output", str(tmp_path)])


def test_axial_and_ring_guard(tmp_path):
    for smiles in ("Oc1ccc2ccccc2c1-c1c(O)ccc2ccccc12", "Cc1cccc(C)c1-c1ccccc1C"):
        with pytest.raises(ValueError, match="Biaryls"):
            load_molecule(Options(smiles=smiles))
    for smiles in ("c1ccc(-c2ccccn2)nc1", "Cc1ccccc1-c1ccccc1CO", "Cc1cccc(C)c1-c1ccccc1"):
        assert len(Organic(load_molecule(Options(smiles=smiles))).q) >= 1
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
    rows.append(dict(x=x, id="close", energy=-2.7))
    groups = grouped(rows, Identity(mol), 0.5)
    assert [g["members"] for g in groups] == [["better", "close"], ["old"]]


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


HEADER = "$vibrational spectrum\n#  mode     symmetry     wave number   IR intensity    selection rules\n"


@pytest.mark.parametrize("tail", ["YES", "YES     NO", "YES     YES"])
def test_wavenumbers_do_not_depend_on_later_columns(tmp_path, tail):
    path = tmp_path / "vibspectrum"
    rows = "     1                      -0.00         0.00000          - \n"
    rows += f"     7        a            -61.83         0.00000         {tail}\n"
    rows += f"     8        a           1115.65         3.65706         {tail}\n$end\n"
    path.write_text(HEADER + rows)
    assert backends._wavenumbers(path) == [0, -61.83, 1115.65]


def test_abnormal_termination_is_not_accepted(tmp_path):
    (tmp_path / "xtbopt.xyz").write_text("1\n energy: -1.0 gnorm: 0.0\nO 0 0 0\n")
    info = dict(method="gfn2", solvent="gas", frequencies=False)
    log = "GEOMETRY OPTIMIZATION CONVERGED\n{}normal termination of xtb\n"
    assert backends.parse(tmp_path, info, ["O"], log.format(""))["energy"] == -backends.HARTREE
    with pytest.raises(ValueError, match="termination"):
        backends.parse(tmp_path, info, ["O"], log.format("ab"))


def test_interpreter_links_are_kept(tmp_path):
    link = tmp_path / "python"
    link.symlink_to(sys.executable)
    assert backends.executable(link) == str(link)
    assert backends.digest(link) == backends.digest(sys.executable)


@pytest.mark.parametrize("good_side", [1, -1, 0])
def test_saddle_is_left_along_its_mode(tmp_path, monkeypatch, good_side):
    starts = []

    def optimize(folder, info, elements, x, timeout):
        x = np.array(x)
        starts.append(x)
        # Turn the hydroxyl hydrogen sideways, as in a real rotation about the C-O bond.
        mode = np.zeros_like(x)
        mode[8] = np.cross(starts[0][8] - starts[0][2], starts[0][1] - starts[0][2])
        side = 0 if len(starts) == 1 else np.sign(np.sum((x - starts[0]) * mode))
        if len(starts) == 1 or side != good_side:
            raise backends.SaddlePoint(-30.0, starts[0], mode)
        return dict(x=x.tolist(), energy=-25, lowest_cm=55)

    monkeypatch.setattr(backends, "describe", lambda m, o, e: dict(method=m, solvent="gas"))
    monkeypatch.setattr(backends, "optimize", optimize)
    cfg = Options(smiles="CCO", refine="gfn2", attempts=4, limit=1, frequencies=True)
    if good_side:
        run(tmp_path, cfg)
    else:
        with pytest.raises(RuntimeError, match="No valid gfn2"):
            run(tmp_path, cfg)
    row = json.loads((tmp_path / "records/gfn2-000000.json").read_text())
    assert row["attempts"][0]["saddle_cm"] == -30
    sides = [None, 1] if good_side == 1 else [None, 1, -1]
    assert [a.get("displaced") for a in row["attempts"]] == sides
    assert np.isclose(np.linalg.norm(starts[1] - starts[0], axis=1).max(), 0.4)
    assert ("energy" in row) == bool(good_side) and (good_side or "Nonpositive" in row["error"])


@pytest.mark.parametrize("adaptive", [False, True])
def test_crashes_are_retried_on_resume(tmp_path, monkeypatch, adaptive):
    broken, calls = [True], []

    def optimize(folder, info, elements, x, timeout):
        calls.append(folder.parent.name)
        if broken[0] and folder.parent.name in ("gfn2-000000", "gfn2-000002"):
            raise RuntimeError("killed")
        return dict(x=np.asarray(x).tolist(), energy=-25 - 0.1 * len(calls), lowest_cm=55)

    monkeypatch.setattr(backends, "describe", lambda m, o, e: dict(method=m, solvent="gas"))
    monkeypatch.setattr(backends, "optimize", optimize)
    cfg = Options(smiles="OCCCO", attempts=40, refine="gfn2", limit=8, adaptive=adaptive)
    first = run(tmp_path, cfg)["stages"][1]
    assert [f["id"] for f in first["failures"]] == ["gfn2-000000", "gfn2-000002"]
    assert not (tmp_path / "records/gfn2-000000.json").exists()
    broken[0] = False
    calls.clear()
    second = run(tmp_path, cfg)["stages"][1]
    assert sorted(calls) == ["gfn2-000000", "gfn2-000002"] and not second["failures"]
    calls.clear()
    assert run(tmp_path, cfg)["stages"][1] == second and not calls


def test_weights_count_equivalent_arrangements(tmp_path):
    mol = load_molecule(Options(smiles="CCCC"))
    result = run(tmp_path / "a", Options(smiles="CCCC", attempts=12))
    trans, gauche = json.loads((tmp_path / "a/mmff.json").read_text())
    assert result["stages"][0]["distinct"] == 2  # mirror images are merged by default
    assert (trans["degeneracy"], gauche["degeneracy"]) == (1, 2)
    ratio = 2 * np.exp(-(gauche["energy"] - trans["energy"]) / (0.0019872 * 298.15))
    assert gauche["weight"] / trans["weight"] == pytest.approx(ratio, rel=1e-3)
    assert gauche["weight"] + trans["weight"] == pytest.approx(1)
    first = next(Chem.SDMolSupplier(str(tmp_path / "a/mmff.sdf")))
    assert float(first.GetProp("weight")) == pytest.approx(trans["weight"], abs=1e-6)
    command = ["--smiles", "CCCC", "--attempts", "12", "--no-merge-mirrors"]
    assert main([*command, "--output", str(tmp_path / "b")]) == 0
    rows = json.loads((tmp_path / "b/mmff.json").read_text())
    assert len(rows) == 3 and sum(r["weight"] for r in rows) == pytest.approx(1)
    assert rows[0]["weight"] == pytest.approx(trans["weight"], rel=1e-3)
    assert Organic(mol).mol.GetNumAtoms() == 14


def test_clashing_starts_are_repaired():
    mol, x = setup("CCCCCCCC")
    s, rng = Organic(mol), np.random.default_rng(4)
    repaired = 0
    for _ in range(200):
        start = s.rotate(x, wrap(rng.choice(np.radians([-60, 60, 180]), len(s.q)) - s.angles(x)))
        if s.check(start) != "clash":
            continue
        fixed = s.tidy(start)
        assert np.abs(wrap(s.angles(fixed) - s.angles(start))).max() < np.radians(10)
        repaired += not s.validated(fixed)
        if repaired == 5:
            break
    assert repaired == 5


def test_error_stops_running_optimizers(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import time
    from PyConSolv.ensemble.workflow import _all

    slow = tmp_path / "xtb"
    slow.write_text("#!/bin/sh\nexec sleep 60\n")
    slow.chmod(0o755)
    info = dict(method="gfn2", solvent="gas", executable=str(slow), frequencies=False)
    pids = []

    def job(i):
        if i == 2:
            while len(backends._running) < 2:
                time.sleep(0.01)
            pids.extend(p.pid for p in backends._running)
            raise KeyboardInterrupt
        folder = tmp_path / str(i)
        folder.mkdir()
        return backends.optimize(folder, info, ["He"], np.zeros((1, 3)), 60)

    begin = time.perf_counter()
    with ThreadPoolExecutor(3) as pool, pytest.raises(KeyboardInterrupt):
        _all(pool, job, range(8))
    assert time.perf_counter() - begin < 10
    assert len(pids) == 2 and not backends._running
    assert not any(Path(f"/proc/{p}").exists() for p in pids)
    assert not (tmp_path / "4").exists()  # job 3 may have started just before the rest was dropped
