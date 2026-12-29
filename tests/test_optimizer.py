"""Internal coordinates, the optimizer and the sources of gradients. The force field supplies energies."""

import os
from pathlib import Path
import stat
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from PyConSolv.ensemble import Options, backends, explore, surface
from PyConSolv.ensemble.identity import Identity
from PyConSolv.ensemble.optimizer import SOFTEST_START, Internal, Model, Transfer, first_gain, minimize, pulled
from PyConSolv.ensemble.search import Organic, load_molecule
from PyConSolv.sampling.molecule import embed

BOHR = surface.BOHR


def system_and_start(smiles, seed=3):
    system = Organic(load_molecule(Options(smiles=smiles)))
    return system, embed(system.mol, seed, tries=20) / BOHR


def force_field(system, calls):
    def evaluate(x):
        calls.append(x)
        energy, gradient = (system.evaluate(x * BOHR, g) for g in (False, True))
        return energy / backends.HARTREE, gradient / backends.HARTREE * BOHR

    return evaluate


@pytest.mark.parametrize(
    "smiles, extra",
    [
        ("OCCOCCO", False),
        ("N#CCCCO", False),
        ("CC#CC#CCO", False),  # two straight bonds in a row
        ("OC1CCCCC1", False),
        ("C1CC1CO", False),
        ("CS(=O)(=O)CCO", False),
        ("C=O", True),  # flat, without a torsion
        ("C#N", True),  # straight
        ("CC#N", True),
    ],
)
def test_internal_coordinates_are_complete_with_correct_derivatives(smiles, extra):
    system, x = system_and_start(smiles)
    x = x + np.random.default_rng(1).normal(0, 0.02, x.shape)
    internal = Internal(system.mol)
    assert internal.whole is extra
    values, derivatives = internal(x)
    assert len(values) == len(internal.constants)
    straight = smiles == "C#N"
    assert np.linalg.matrix_rank(derivatives, tol=1e-4) >= x.size - (5 if straight else 6)
    numeric = np.empty_like(derivatives)
    for i, shift in enumerate(1e-5 * np.eye(x.size)):
        shift = shift.reshape(x.shape)
        ahead, behind = internal(x + shift)[0], internal(x - shift)[0]
        numeric[:, i] = internal.difference(ahead, behind) / 2e-5
    assert np.abs(derivatives - numeric).max() < 1e-6


def test_no_torsion_ends_on_its_own_axis():
    system, x = system_and_start("N#CCCCO")
    internal = Internal(system.mol)
    for i, j, k, m in internal.torsions:
        for a, b, c in ((i, j, k), (j, k, m)):
            u, v = x[a] - x[b], x[c] - x[b]
            assert abs(u @ v) < 0.98 * np.linalg.norm(u) * np.linalg.norm(v)


def test_large_torsion_step_keeps_the_rest():
    system, x = system_and_start("CCCCCC")
    internal = Internal(system.mol)
    before = internal(x)[0]
    step = np.zeros(len(before))
    j, k = system.q[0][1:3]
    around = [{b, c} == {j, k} for _, b, c, _ in internal.torsions]
    step[internal.turns] = np.where(around, 1.0, 0.0)
    after = internal.values(Model(internal, x, 0.0, np.zeros(x.shape)).moved(step))
    change = internal.difference(after, before)
    assert np.abs(change - step).max() < 0.01  # one per cent of the turn


@pytest.mark.parametrize("smiles", ["OCCOCCO", "CC(=O)NCCO", "OC1CCCCC1", "CC#CCCO", "CS(=O)(=O)CCCO"])
def test_optimizer_finds_the_minimum_of_the_force_field(smiles):
    system, x = system_and_start(smiles)
    calls = []
    y, energy, converged = minimize(Internal(system.mol), force_field(system, calls), x)
    assert converged and len(calls) < 40
    reference = system.relax(y * BOHR, 5000)
    assert not reference.reason
    assert energy * backends.HARTREE - reference.energy < 0.02
    assert Identity(system.mol, merge_mirrors=True).equivalent(y * BOHR, reference.x)


@pytest.mark.parametrize("smiles", ["OCCOCCO", "N#CCCCO", "OC1CCCCC1", "C=O"])
def test_starting_hessian_has_the_curvature_of_the_force_field(smiles, monkeypatch):
    system, x = system_and_start(smiles)
    x = system.relax(x * BOHR, 5000).x / BOHR
    internal = Internal(system.mol)
    monkeypatch.setattr(explore, "_worker", dict(system=system, internal=internal))
    b = internal(x)[1]
    mixed = b.T @ explore._hessian(x) @ b
    surface = force_field(system, [])
    rng = np.random.default_rng(2)
    centred = x - x.mean(0)
    overall = [np.tile(e, (len(x), 1)).ravel() for e in np.eye(3)]
    overall += [np.cross(centred, e).ravel() for e in np.eye(3)]
    overall = np.linalg.qr(np.transpose(overall))[0]
    for _ in range(12):
        d = rng.normal(size=x.size)
        d -= overall @ (overall.T @ d)
        d /= np.linalg.norm(d)
        shift = 2e-3 * d.reshape(x.shape)
        numeric = ((surface(x + shift)[1] - surface(x - shift)[1]).ravel() @ d) / 4e-3
        assert d @ mixed @ d == pytest.approx(numeric, rel=0.03)
    assert np.linalg.eigvalsh(explore._hessian(x)).min() > 0.01 * SOFTEST_START


def test_starting_hessian_improves_steps_and_forecast(monkeypatch):
    """On the surface that the Hessian comes from, the first model is almost exact."""
    system, x = system_and_start("CCCCCCO")
    internal, rng = Internal(system.mol), np.random.default_rng(5)
    monkeypatch.setattr(explore, "_worker", dict(system=system, internal=internal))
    bottom = system.relax(x * BOHR, 5000)
    start = bottom.x / BOHR + rng.normal(0, 0.03, x.shape)
    counts = []
    for hessian in (None, explore._hessian(start)):
        calls = []
        surface = force_field(system, calls)
        *_, converged = minimize(internal, surface, start, hessian=hessian)
        assert converged
        counts.append(len(calls))
    assert counts[1] < 0.8 * counts[0]
    energy, gradient = force_field(system, [])(start)
    loss = bottom.energy / backends.HARTREE - energy
    assert first_gain(internal, start, energy, gradient, explore._hessian(start)) == pytest.approx(
        loss, rel=0.1
    )


def test_a_transferred_hessian_has_the_contacts_of_the_new_structure(monkeypatch):
    system, x = system_and_start("OCCCCO")
    x = system.relax(x * BOHR, 5000).x / BOHR
    y = system.rotate(x * BOHR, np.full(len(system.q), 1.0)) / BOHR
    internal = Internal(system.mol)
    monkeypatch.setattr(explore, "_worker", dict(system=system))
    b = internal.derivatives(x)
    cartesian = b.T @ explore._hessian(x) @ b
    ends = np.zeros(len(x))
    ends[[0, 5]] = 1, -1

    def spring(x):  # between the oxygen atoms
        v = np.outer(ends, x[0] - x[5]).ravel() / np.linalg.norm(x[0] - x[5])
        return 0.05 * np.outer(v, v)

    without = Transfer(internal, x, cartesian, lambda x: np.zeros((x.size, x.size)))
    known = Transfer(internal, x, cartesian + spring(x), spring)
    assert np.abs(spring(x) - spring(y)).max() > 0.01
    for z in (x, y):
        b = internal.derivatives(z)
        assert np.abs(b.T @ (known(internal, z) - without(internal, z)) @ b - spring(z)).max() < 5e-4


def test_whoever_ends_an_optimization_sees_where_it_goes():
    system, x = system_and_start("OCCOCCO")
    calls, asked = [], []
    watch = lambda x, energy, change, target: asked.append((len(calls), x, energy, change, target))
    y, energy, converged = minimize(Internal(system.mol), force_field(system, calls), x, stop=watch)
    assert converged is True and len(asked) == len(calls) - 1
    assert all(target is calls[place] for place, *_, target in asked)  # the next structure
    energies = [row[2] for row in asked]
    assert all(b < a + 1e-4 for a, b in zip(energies, energies[1:])) and asked[0][1] is x
    calls.clear()
    y, _, answer = minimize(Internal(system.mol), force_field(system, calls), x, stop=lambda *_: "enough")
    assert answer == "enough" and y is x and len(calls) == 1


def test_a_spring_leaves_no_trace():
    """When it goes, the optimizer continues on the surface alone, and with short steps."""
    system, x = system_and_start("OCCCCO")
    x = system.relax(x * BOHR, 5000).x / BOHR
    internal, surface, asked = Internal(system.mol), force_field(system, []), []
    apart = np.linalg.norm(x[0] - x[5])
    simple = np.diag(internal.constants)
    watch = lambda *place: asked.append(place)
    pulled(internal, surface, x, simple, atoms=(0, 5), length=apart - 2.0, force=0.02, stop=watch)
    y, energy, change, target = asked[0]
    assert np.linalg.norm(y[0] - y[5]) < apart - 0.5
    assert energy == pytest.approx(surface(y)[0], abs=1e-9)
    size = np.linalg.norm(internal.difference(internal.values(target), internal.values(y)))
    slope = (surface(y)[1] * (target - y)).sum()
    assert 0.05 < size < 0.11 and 1.1 * slope < change < 0.4 * slope < -5e-5


def test_optimizer_reports_when_it_runs_out_of_steps():
    system, x = system_and_start("OCCOCCO")
    calls = []
    *_, converged = minimize(Internal(system.mol), force_field(system, calls), x, limit=3)
    assert not converged and len(calls) == 3


def test_failed_optimizations_still_cost(monkeypatch):
    system, x = system_and_start("OCCO")

    class Failing:
        evaluations = 0

        def __call__(self, x):
            self.evaluations += 1
            if self.evaluations == 4:
                raise RuntimeError("SCF not converged")
            return force_field(system, [])(x)

    parts = dict(system=system, internal=Internal(system.mol), surface=Failing)
    monkeypatch.setattr(explore, "_worker", parts)
    assert explore._relax((x * BOHR, -5.0, np.zeros((len(x), 3)))) == dict(evaluations=4)


FAKE = """#!/bin/sh
echo "$@" > arguments
echo "          | TOTAL ENERGY              -11.394334830540 Eh   |"
cat > gradient <<END
\\$grad
  cycle =      1    SCF energy =   -11.39433483054   |dE/dxyz| =  0.001
      0.0      0.0      0.0      C
      0.0      0.0      2.0      O
   1.5000000000000D-03  -2.0000000000000D-03   0.0000000000000D+00
  -1.5000000000000E-03   2.0000000000000E-03   0.0000000000000E+00
\\$end
END
exit ${FAKE_EXIT:-0}
"""


def test_program_reads_energy_and_gradient(tmp_path, monkeypatch):
    path = tmp_path / "xtb"
    path.write_text(FAKE)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    info = dict(method="gfn2", solvent="chloroform", executable=str(path))
    program = surface.open_surface(info, ["C", "O"], 10)
    energy, gradient = program(np.array([[0.0, 0, 0], [0, 0, 2.0]]))
    assert energy == -11.394334830540 and program.evaluations == 1
    assert np.allclose(gradient, [[1.5e-3, -2e-3, 0], [-1.5e-3, 2e-3, 0]])
    monkeypatch.setenv("FAKE_EXIT", "3")
    with pytest.raises(RuntimeError):
        program(np.zeros((2, 3)))
    assert program.evaluations == 2


def test_crashed_program_is_started_once_more(tmp_path):
    path = tmp_path / "xtb"
    script = FAKE.replace("exit ${FAKE_EXIT:-0}", 'touch "$0.used$(ls "$0".used* 2>/dev/null | wc -l)"\nexit 0')
    crash = '[ -e "$0.used0" ] || { touch "$0.used0"; exit 137; }\n'
    path.write_text(script.replace("#!/bin/sh\n", "#!/bin/sh\n" + crash))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    info = dict(method="gfn2", solvent="gas", executable=str(path))
    program = surface.open_surface(info, ["C", "O"], 10)
    assert program(np.array([[0.0, 0, 0], [0, 0, 2.0]]))[0] == -11.394334830540
    path.write_text("#!/bin/sh\nkill -9 $$\n")
    with pytest.raises(surface.Crash):
        program(np.zeros((2, 3)))


def test_engine_is_the_program_for_gxtb():
    assert surface.engine("gxtb") == "xtb"
    assert surface.engine("gfn2").split()[0] in ("xtb", "tblite")


def test_old_versions_of_the_library_are_refused(monkeypatch):
    """The solvent models of tblite 0.4.0 are not those of xTB."""
    version = (0, 4, 0)
    monkeypatch.setitem(sys.modules, "tblite", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "tblite.library", SimpleNamespace(get_version=lambda: version))
    with pytest.raises(RuntimeError, match="tblite 0.4.0 is too old"):
        surface.engine("gfn2")
    assert surface.engine("gxtb") == "xtb"
    version = (0, 10, 1)
    assert surface.engine("gfn2") == "tblite 0.10.1"


def test_library_agrees_with_the_program():
    pytest.importorskip("tblite")
    if not os.environ.get("LOADEDMODULES", "").count("xtb"):
        pytest.skip("needs the xTB module")
    system, x = system_and_start("OCCO")
    for solvent in ("gas", "water", "chloroform"):
        options = Options(smiles="OCCO", refine="gfn2", solvent=solvent)
        info = backends.describe("gfn2", options, system.elements)
        library = surface.Library(info, system.elements)(x)
        program = surface.Program(info, system.elements, 60)(x)
        assert library[0] == pytest.approx(program[0], abs=1e-6)
        assert np.abs(library[1] - program[1]).max() < 1e-4


@pytest.mark.skipif(not Path("/proc/self/maps").exists(), reason="needs /proc")
def test_limiting_threads_leaves_the_libraries_usable():
    surface.limit_threads()
    a = np.random.default_rng(2).normal(size=(60, 60))
    assert np.allclose(np.linalg.solve(a, a), np.eye(60))
