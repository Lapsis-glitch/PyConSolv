"""Checks of the second comparison with CREST: who is taken, what runs when, and the additional results."""

import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from PyConSolv.ensemble.complexes import Complex, load_complex, read_xyz

COMPLEX = Path(__file__).parent / "Testfiles" / "complexes" / "AQAHUY.xyz"


@pytest.fixture
def panel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import m10_panel

    monkeypatch.setattr(m10_panel.first, "FREEDOM", m10_panel.first.FREEDOM)  # restored after the test
    return m10_panel


@pytest.fixture
def copies():
    """Thirteen entries with the same complex, moved by 0, 1, 2, ... The last one has the name of a used one."""
    elements, x = read_xyz(COMPLEX)
    names = [f"C{k:02d}" for k in range(12)] + ["TUXLEE"]
    return Complex(load_complex(COMPLEX)), [(name, 0, elements, x + k) for k, name in enumerate(names)]


def test_who_is_taken(panel, copies, monkeypatch, tmp_path):
    system, everything = copies
    origin, seen = everything[0][3], []

    def shift(x):
        return round(float((x - origin).mean()), 2)

    def examine(charge, elements, x):
        return "size" if shift(x) % 2 == 1 else system  # every second one does not fit

    def relaxed(system, charge, x):
        seen.append(shift(x))
        return None if len(seen) == 2 else x + 0.25  # the second one does not survive

    monkeypatch.setattr(panel, "examine", examine)
    monkeypatch.setattr(panel, "relaxed", relaxed)
    rows, reasons = panel.draw(everything, 10, tmp_path)
    assert [r["name"] for r in rows] == [f"C{seen[k]:02.0f}" for k in (0, 2, 3)]
    assert reasons == {"first comparison": 1, "size": 6, "changes with GFN2": 1, "metal": 2, "taken": panel.PER_METAL}
    for r in rows:  # the relaxed geometry counts, not that of the database
        assert shift(read_xyz(tmp_path / f"{r['name']}.xyz")[1]) == int(r["name"][1:]) + 0.25


def test_only_rotatable_bonds_count(panel, monkeypatch):
    elements, x = read_xyz(COMPLEX.with_name("LAVSOR.xyz"))
    system = Complex(load_complex(COMPLEX.with_name("LAVSOR.xyz")))
    n = len(system.q)
    assert (n, system.ring_freedom) == (4, 2)
    monkeypatch.setattr(panel.first, "ATOMS", (len(elements), len(elements)))
    for rotors, fits in (((n, n), True), ((0, n - 1), False), ((n + 1, n + 2), False)):
        monkeypatch.setattr(panel, "ROTORS", rotors)
        found = panel.examine(0, elements, x)
        assert isinstance(found, Complex) if fits else found == "rotors"
    monkeypatch.setattr(panel.first, "ATOMS", (1, 2))
    assert panel.examine(0, elements, x) == "size"


def test_the_order_is_fixed(panel, copies, monkeypatch, tmp_path):
    system, everything = copies
    monkeypatch.setattr(panel, "examine", lambda *entry: system)
    monkeypatch.setattr(panel, "relaxed", lambda system, charge, x: x)
    order = [everything[k][0] for k in np.random.default_rng(panel.SEED).permutation(13)]
    assert [r["name"] for r in panel.draw(everything, 2, tmp_path)[0]] == [n for n in order if n != "TUXLEE"][:2]


def test_conformers_with_new_bonds_do_not_count(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import m10_bonds

    def row(energy, crest, found_at):
        return dict(energy=energy, crest=crest, rotamer=False, found_at=found_at)

    rows = [
        row(-10.0, False, 10.0),  # the lowest one has a new bond, but the window still starts there
        row(-9.0, True, 20.0),
        row(-8.5, True, None),
        row(-8.0, False, 30.0),
        row(-7.5, False, 200.0),  # found after the budget was used up
        row(-6.9, True, 40.0),  # above the window
    ]
    shares = dict(crest=dict(sampled=4, minima=2), pyconsolv=dict(sampled=4, minima=4), both=dict(sampled=0, minima=0))
    d = dict(rows=rows, shares=shares, pyconsolv=dict(budget=100))
    crest, ours, left_out = m10_bonds.remaining(d, [True] + [False] * 5)
    # One of both programs, half of one of CREST and two of PyConSolv, of which one is late.
    assert (crest, ours, left_out) == (pytest.approx(1.5 / 3.5), pytest.approx(2 / 3.5), 1)
    assert m10_bonds.remaining(d, [True] * 6) == (None, None, 5)


@pytest.fixture
def topology(monkeypatch, tmp_path):
    """The recount with a program that removes what has its first atom at x = 1, or at x = 2 as a clash."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import m10_topology

    program = tmp_path / "crest"
    program.write_text(f"""#!/bin/sh
[ "$*" = "input.xyz --cregen one.xyz --ewin 1000 -T 1" ] || exit 1
first=$(sed -n 3p one.xyz | awk '{{print int($2)}}')
echo "$first $(sed -n 3p input.xyz | awk '{{print int($2)}}')" >> {tmp_path}/calls
[ $first = 2 ] && echo " number of removed clashes        :         1" && exit 1
[ $first = 3 ] && exit 1
echo " # bonds in reference structure   :         1"
[ $first = 1 ] && echo " number of topology mismatches    :         1"
echo "CREST terminated normally."
""")
    program.chmod(0o755)
    monkeypatch.setattr(m10_topology, "CREST", program)
    return m10_topology


def test_conformers_that_crest_removes_do_not_count(topology, tmp_path):
    def row(energy, first, crest, rotamer, found_at):
        x = [[first, 0.0, 0.0], [first, 1.0, 0.0]]
        return dict(energy=energy, x=x, crest=crest, rotamer=rotamer, found_at=found_at)

    rows = [
        row(-10.0, 1, False, False, 10.0),  # removed, but the window still starts here
        row(-9.5, 2, False, False, 20.0),  # removed as well
        row(-9.0, 0, False, False, 30.0),
        row(-8.5, 0, False, False, 200.0),  # found after the budget was used up
        row(-8.0, 1, True, False, 40.0),  # CREST has it, so it counts
        row(-7.5, 1, False, True, None),  # CREST has it as a rotamer
        row(-7.2, 0, True, False, None),
        row(-6.9, 1, False, False, 50.0),  # above the window
    ]
    d = dict(rows=rows, shares={}, pyconsolv=dict(budget=100))
    with ThreadPoolExecutor(2) as pool:
        crest, ours, *numbers = topology.recounted(d, ["O", "H"], np.full((2, 3), 7.0), pool)
    assert (crest, ours) == (pytest.approx(3 / 5), pytest.approx(2 / 5))
    assert numbers == [(2, 4), (2, 3)]
    calls = (tmp_path / "calls").read_text().split("\n")[:-1]
    assert sorted(calls) == ["0 7"] * 3 + ["1 7"] * 3 + ["2 7"]  # with the start structure as the input


def test_a_failed_sorting_is_not_a_result(topology):
    row = dict(energy=-1.0, x=[[3.0, 0.0, 0.0], [3.0, 1.0, 0.0]])
    with pytest.raises(RuntimeError, match="sorting of CREST failed"):
        topology.removed((["O", "H"], np.zeros((2, 3)), row))


# Stands for m9_compare.py, m10_bonds.py and m10_exposure.py. B is refused by CREST. The CREST of A stands still
# and that of C reports a crash and hangs. Both work after they have been ended.
STAND_IN = """
import os, subprocess, sys
from pathlib import Path

root, script, words = Path(os.environ["M9_ROOT"]), Path(sys.argv[0]).stem, sys.argv[1:]
name = words[-1]
with open(root / "calls", "a") as log:
    print(script, *[w for w in words if "/" not in w], file=log)
if words[0] == "crest":
    (root / "crest").mkdir(exist_ok=True)
    if name in "AC":
        folder = root / name
        folder.mkdir()
        (folder / "log").write_text("Program received signal SIGABRT" if name == "C" else "")
        assert subprocess.run([Path(__file__).with_name("crest"), "1000"], cwd=folder).returncode == -9
    (root / "crest" / (name + (".failed" if name == "B" else ".json"))).write_text("{}")
elif words[0] == "search":
    (root / "search" / name).mkdir(parents=True)
    (root / "search" / name / ("failed.json" if name == "D" else "cost.json")).write_text("{}")
"""


def test_what_runs_when(monkeypatch, tmp_path, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import m10_run

    root, tools = tmp_path / "root", tmp_path / "tools"
    root.mkdir()
    tools.mkdir()
    shutil.copy(shutil.which("sleep"), tools / "crest")
    if subprocess.run([tools / "crest", "0"]).returncode:
        pytest.skip("the sleep of this system cannot be renamed")
    for script in ("m9_compare", "m10_bonds", "m10_exposure"):
        (tools / f"{script}.py").write_text(STAND_IN)
    rows = [dict(name=n, atoms=a) for n, a in (("A", 50), ("B", 60), ("C", 40), ("D", 45), ("E", 70))]
    (tmp_path / "panel.json").write_text(json.dumps(dict(panel=rows)))
    (root / "slots").write_text("1")  # one job at a time, although four are allowed
    for key, value in dict(ROOT=root, TOOLS=tools, PAUSE=0.05, CRASHED=0.2, IDLE=0.6).items():
        monkeypatch.setattr(m10_run, key, value)
    assert m10_run.main(tmp_path, 3, 4, 2) == 0
    assert (root / "calls").read_text().splitlines() == [
        "m9_compare crest 1 4 B",  # the largest one of the panel
        "m9_compare crest 1 4 A",
        "m9_compare crest 1 4 D",  # the first reserve, because CREST has refused B
        "m9_compare crest 1 4 C",
        "m9_compare search 0.4 1 2 A",
        "m9_compare search 0.4 1 2 D",
        "m9_compare search 0.4 1 2 C",
        "m9_compare verify 16 A C D",
        "m9_compare table A B C D",
        "m10_bonds A B C D",
        "m10_exposure A C D",
    ]
    ended = (root / "logs" / "ended.log").read_text().splitlines()
    assert [line.split(" ", 2)[2] for line in ended] == ["A: no CPU time", "C: fatal signal in the log"]
    assert "CREST 3 of 3 finished, 1 refused, 2 crashed runs ended | searches 3 finished" in capsys.readouterr().out


@pytest.mark.parametrize(
    "last, expected",
    [
        ("echo CREST terminated normally", True),
        ("echo ERROR: AddressSanitizer: heap-buffer-overflow; echo CREST terminated normally", False),
        ("exit 1", False),
    ],
)
def test_who_needs_the_fix(monkeypatch, tmp_path, last, expected):
    if shutil.which("setarch") is None or subprocess.run(["setarch", "-R", "true"]).returncode:
        pytest.skip("setarch is not allowed here")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import m10_exposure

    program = tmp_path / "crest"
    program.write_text(f'#!/bin/sh\n[ "$*" = "input.xyz --xhrotors --gfn2 -T 02 --alpb ch2cl2 --chrg -1" ] || exit 1\n{last}\n')
    program.chmod(0o755)
    monkeypatch.setattr(m10_exposure, "ASAN", program)
    assert m10_exposure.ends_normally((["O", "H"], np.eye(3)[:2], -1, "dichloromethane")) is expected


@pytest.fixture
def control(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import m9_compare
    import m10_control

    monkeypatch.setattr(m9_compare, "measured", m9_compare.measured)  # restored after the test
    for module in (m9_compare, m10_control, m10_control.m10_run):
        monkeypatch.setattr(module, "ROOT", tmp_path / "control")
    return m10_control


def test_the_control_only_adds_an_option(control, monkeypatch, tmp_path):
    import m9_compare

    program = tmp_path / "crest"  # one conformer, which is the input
    program.write_text("""#!/bin/sh
sed "2s/.*/energy=-1.0/" input.xyz | tee crest_rotamers.xyz > crest_conformers.xyz
echo "options: $*"
echo "Total number of energy+grad calls: 1.2E+03"
echo "CREST terminated normally"
""")
    program.chmod(0o755)
    monkeypatch.setattr(m9_compare, "CREST", program)
    shutil.copy(COMPLEX, tmp_path / "A.xyz")
    (tmp_path / "panel.json").write_text(json.dumps(dict(panel=[dict(name="A", charge=0)])))
    control.crest(tmp_path, "A", "3")
    done = json.loads((tmp_path / "control" / "crest" / "A.json").read_text())
    usual = "input.xyz --imtdgc --gfn2 -T 3 --alpb ch2cl2"
    more = "--notopo 1,2,3,5,6"  # zinc and the two iodine and two nitrogen atoms that bind to it
    assert (done["command"], done["calls"]) == ([str(program), *usual.split(), *more.split()], 1200)
    assert f"options: {usual} {more}\n" in (tmp_path / "control" / "crest" / "A-1.log").read_text()


@pytest.mark.parametrize("calls, budget", [(500, 200), (2000, 400)])
def test_the_control_takes_the_searches_over(control, tmp_path, calls, budget):
    rows = [dict(name=n, atoms=9, charge=0) for n in "ABC"]
    (tmp_path / "panel.json").write_text(json.dumps(dict(panel=rows)))
    for name in "ABC":
        (tmp_path / f"{name}.xyz").write_text(name)
    for folder in ("crest", "control/crest", "search/A", "search/C"):
        (tmp_path / folder).mkdir(parents=True)
    for name in "AC":  # B was refused
        (tmp_path / "crest" / f"{name}.json").write_text("{}")
        (tmp_path / "control" / "crest" / f"{name}.json").write_text(json.dumps(dict(calls=calls)))
    (tmp_path / "search" / "A" / "cost.json").write_text(json.dumps(dict(budget=400, calls=403.0, errors=[])))
    (tmp_path / "search" / "C" / "failed.json").write_text("{}")
    folder, count = control.finished(tmp_path, tmp_path)
    assert ([r["name"] for r in json.loads((folder / "panel.json").read_text())["panel"]], count) == (["A", "C"], 2)
    assert sorted(p.name for p in folder.iterdir()) == ["A.xyz", "C.xyz", "panel.json"]
    for name in "AC":
        control.adopt(tmp_path, name)
        assert control.m10_run.state(name) == "done"
    cost = json.loads((tmp_path / "control" / "search" / "A" / "cost.json").read_text())
    assert cost == dict(budget=budget, calls=budget, errors=[])
    assert json.loads((tmp_path / "search" / "A" / "cost.json").read_text())["budget"] == 400  # the old one stays
