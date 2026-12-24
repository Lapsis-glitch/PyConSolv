"""M8: CPU time per evaluation of PyConSolv relative to CREST, measured side by side.

The speed of a computer changes with its load, temperature and power settings, so CPU times from
different hours cannot be compared. Here each molecule gets one search with the budget of the
comparison. Short CREST runs of the same molecule (--mquick) run next to it, one after the other,
until the search ends. Dividing by the evaluations gives the cost per evaluation.

Short and default CREST runs cost the same per evaluation. For triethylene glycol it was 0.80 and
0.78 of a fixed GFN2 calculation that was timed once a minute.

usage: m8_cpu.py run FRACTION OUTPUT_DIR NAME...      (small or development molecules, all at once)
       m8_cpu.py table OUTPUT_DIR
"""

import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from m8_crest import CREST
from m8_panel import SMALL, flexible

HERE = Path(__file__).resolve().parent
PYTHON = dict(os.environ, PYTHONPATH=f"{HERE}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
SHORT = "import sys, m8_crest; print(*m8_crest.trial((*sys.argv[1:3], int(sys.argv[3]), 'water', 86400)))"


def measure(name, fraction, folder):
    panel, smiles = "small" if name in SMALL else "development", {**SMALL, **flexible()[0]}[name]
    command = [sys.executable, HERE / "m8_search.py", panel, "100", "water", str(fraction), "1", "1"]
    env = dict(PYTHON, M8_SEARCH_ROOT=str(folder / "search"))
    search = subprocess.Popen([*command, name], env=env, stdout=subprocess.DEVNULL)
    env = dict(PYTHON, M8_CREST_ROOT=str(folder / "crest"), M8_CREST=str(folder / "short.sh"))
    seed = 100
    while search.poll() is None:
        command = [sys.executable, "-c", SHORT, name, smiles, str(seed)]
        subprocess.run(command, env=env, stdout=subprocess.DEVNULL, check=True)
        seed += 1
    return f"{name}: {seed - 100} short CREST runs next to the search"


def table(folder):
    ratios = []
    for path in sorted(folder.glob("search/*/cost.json")):
        name, cost = path.parent.name.split("-100-")[0], json.loads(path.read_text())
        calls = cpu = 0
        for run in folder.glob(f"crest/{name}-*-water.json"):
            log = run.with_suffix(".log").read_text(errors="replace")
            calls += float(re.findall(r"Total number of energy\+grad calls:\s+(\S+)", log)[-1])
            cpu += json.loads(run.read_text())["cpu"]
        ours, theirs = 1000 * cost["cpu"] / cost["calls"], 1000 * cpu / calls
        ratios.append(ours / theirs)
        print(
            f"{name:6s} CREST {calls:7.0f} calls, {theirs:6.2f} ms each | PyConSolv "
            f"{cost['calls']:7.0f} evaluations, {ours:6.2f} ms each | ratio {ratios[-1]:.2f}"
        )
    print(f"largest ratio {max(ratios):.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(Path(sys.argv[2]).resolve())
    else:
        fraction, folder, names = float(sys.argv[2]), Path(sys.argv[3]).resolve(), sys.argv[4:]
        (folder / "crest").mkdir(parents=True)
        (folder / "short.sh").write_text(f'#!/bin/sh\nexec "{CREST}" "$@" --mquick\n')
        (folder / "short.sh").chmod(0o755)
        with ThreadPoolExecutor(len(names)) as pool:
            for line in pool.map(lambda n: measure(n, fraction, folder), names):
                print(line, flush=True)
