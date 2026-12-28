"""M10: the same comparison with a CREST that keeps structures with other bonds.

CREST compares the bonds of its structures with those of its input and removes structures with any
difference. It derives the bonds from distances, and around a metal, a tenth of an angstrom can decide.
It, therefore, also removes conformers that have all bonds of the input (first amendment in
docs/m10-protocol.md). With the option --notopo and a list of atoms, the check leaves out these atoms.

This script repeats the CREST runs of a comparison without the check for the metal and the atoms that bind
to it in the input. CREST still compares all other bonds and removes structures with a separated ligand.
The scoring is the same. The searches are not repeated. A conformer counts if its search had found it
within 0.4 times the evaluations of the new CREST run, and within its old budget. m10_run.py decides what
runs when, ends crashed runs and writes the tables.

usage: m10_control.py SOURCE PANEL SLOTS WORKERS
       (SOURCE is the folder of the comparison, PANEL its panel, M9_ROOT the folder for the control)
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import m10_run

ROOT = m10_run.ROOT


def option(complex_):
    """The option for the metal and its donor atoms. CREST counts atoms from 1."""
    from m9_compare import options, workflow

    metals = workflow.setup(options(complex_))[0].metals
    atoms = {a + 1 for metal, donors in metals.items() for a in (metal, *donors)}
    return ["--notopo", ",".join(map(str, sorted(atoms)))]


def crest(panel, name, threads):
    """One CREST run as in m9_compare.py, with one more option."""
    import m9_compare

    complex_ = m9_compare.panel(panel)[name]
    more, usual = option(complex_), m9_compare.measured

    def measured(command, *settings):
        if more[0] not in command:
            command += more  # the same list is stored with the result
        return usual(command, *settings)

    m9_compare.measured = measured
    print(*m9_compare.crest((name, complex_, int(threads))), flush=True)


def adopt(source, name):
    """The search of the comparison, with the budget that the new CREST run allows. Waits until it has ended."""
    old, new = (Path(root) / "search" / name for root in (source, ROOT))
    while not any((old / f"{end}.json").exists() for end in ("cost", "failed")):
        time.sleep(m10_run.PAUSE)
    part = new.with_suffix(".part")
    shutil.copytree(old, part, dirs_exist_ok=True)
    if (part / "cost.json").exists():
        cost = json.loads((part / "cost.json").read_text())
        calls = json.loads((ROOT / "crest" / f"{name}.json").read_text())["calls"]
        cost["budget"] = min(cost["budget"], round(float(m10_run.FRACTION) * calls))
        cost["calls"] = min(cost["calls"], cost["budget"])  # what comes later does not count
        (part / "cost.json").write_text(json.dumps(cost))
    part.replace(new)


def finished(source, panel):
    """A panel in ROOT with the complexes that have a finished CREST run in the comparison."""
    folder = ROOT / "panel"
    folder.mkdir(parents=True, exist_ok=True)
    rows = json.loads((panel / "panel.json").read_text())["panel"]
    rows = [r for r in rows if (source / "crest" / f"{r['name']}.json").exists()]
    for r in rows:
        shutil.copy(panel / f"{r['name']}.xyz", folder)
    (folder / "panel.json").write_text(json.dumps(dict(panel=rows)))
    return folder, len(rows)


def main(source, panel, slots, workers):
    def start(kind, name, folder, _):
        settings = [folder, name, os.environ.get("CREST_THREADS", "4")] if kind == "crest" else [source, name]
        command, env = m10_run.call("m10_control.py", kind, *settings)
        with open(ROOT / "logs" / f"{kind}-{name}.log", "ab") as log:
            return subprocess.Popen(command, stdout=log, stderr=log, env=env)

    m10_run.start = start
    return m10_run.main(*finished(source, panel), slots, workers)


if __name__ == "__main__":
    if sys.argv[1] in ("crest", "search"):
        dict(crest=crest, search=adopt)[sys.argv[1]](*sys.argv[2:])
    else:
        sys.exit(main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3]), int(sys.argv[4])))
