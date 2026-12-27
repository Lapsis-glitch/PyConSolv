"""M10: run a whole comparison with CREST, several complexes at a time, and score it at the end.

m9_compare.py does the work, one complex per call. This script only decides what runs when.

- At most SLOTS jobs run at a time, or as many as the file ROOT/slots says, which may change during the
  run. A CREST job has 4 threads (or CREST_THREADS), a search has WORKERS processes.
- The largest complexes come first, because the last jobs decide when everything is finished. A search
  starts when CREST has set its budget and no CREST job is waiting.
- If CREST fails twice, the next reserve of the panel takes its place.
- A crashed CREST can hang instead of ending. A run is ended if its log reports a fatal signal and it is
  still there a minute later, or if it uses no CPU time for 15 minutes. It counts as a failed run.
- When all complexes are finished, they are scored, and the tables are written.

What is finished is read from the files in ROOT, so the same command goes on after an interruption. The
output has only the numbers of finished and failed runs. Names and results are in ROOT/logs.

usage: m10_run.py PANEL COUNT SLOTS WORKERS
       (M9_ROOT is ROOT, M8_CREST the CREST program, M10_ASAN the program for m10_exposure.py)
"""

import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("M9_ROOT", "runs/m10")).resolve()
FRACTION = "0.4"  # evaluations of the search as a share of those of CREST
PAUSE, CRASHED, IDLE = 5, 60, 900  # seconds between two looks, and until a crashed or an idle run is ended


def state(name):
    """What a complex waits for: crest or search. Otherwise it is done, or refused by CREST."""
    if (ROOT / "crest" / f"{name}.failed").exists():
        return "refused"
    if not (ROOT / "crest" / f"{name}.json").exists():
        return "crest"
    folder = ROOT / "search" / name
    finished = (folder / "cost.json").exists() or (folder / "failed.json").exists()
    return "done" if finished else "search"


def call(script, *arguments):
    """Command and environment for another script of this folder, with the code next to it."""
    env = dict(os.environ, M9_ROOT=str(ROOT), PYTHONPATH=f"{TOOLS.parent / 'src'}:{TOOLS}")
    return [sys.executable, str(TOOLS / script), *map(str, arguments)], env


def start(kind, name, panel, workers):
    settings = ["1", os.environ.get("CREST_THREADS", "4")] if kind == "crest" else [FRACTION, "1", workers]
    command, env = call("m9_compare.py", kind, panel, *settings, name)
    with open(ROOT / "logs" / f"{kind}-{name}.log", "ab") as log:
        return subprocess.Popen(command, stdout=log, stderr=log, env=env)


def finish(script, log, *arguments):
    """Run one of the last steps and return its exit code."""
    command, env = call(script, *arguments)
    with open(ROOT / "logs" / f"{log}.log", "ab") as stream:
        return subprocess.run(command, stdout=stream, stderr=stream, env=env).returncode


def descendants(pid):
    """All processes that a process has started, directly or not."""
    children, found = {}, [pid]
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                parent = int((entry / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError):
                continue
            children.setdefault(parent, []).append(int(entry.name))
    for p in found:
        found += children.get(p, [])
    return found[1:]


def look(pid):
    """CPU time of a CREST process and whether its log reports a fatal signal. None for other processes."""
    try:
        if os.path.basename(os.readlink(f"/proc/{pid}/exe")) != "crest":
            return None
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        with open(f"/proc/{pid}/cwd/log", "rb") as log:
            log.seek(max(0, os.fstat(log.fileno()).st_size - 3000))
            return int(fields[11]) + int(fields[12]), b"Program received signal" in log.read()
    except (OSError, IndexError):
        return None


def end_crashed(running, seen):
    """End the CREST runs that have crashed or stand still. Returns the number of ended runs.

    `seen` counts the looks without a change. It only grows while this script runs, so a pause of all
    jobs does not count.
    """
    ended = 0
    for name, (kind, process) in running.items():
        for pid in descendants(process.pid) if kind == "crest" else []:
            now = look(pid)
            if now is None:
                continue
            (cpu, fatal), (before, idle, crashed) = now, seen.get(pid, (-1, 0, 0))
            seen[pid] = cpu, idle + 1 if cpu == before else 0, crashed + 1 if fatal else 0
            if seen[pid][2] * PAUSE > CRASHED or seen[pid][1] * PAUSE > IDLE:
                os.kill(pid, signal.SIGKILL)
                ended += 1
                reason = "fatal signal in the log" if fatal else "no CPU time"
                with open(ROOT / "logs" / "ended.log", "a") as log:
                    log.write(f"{time.strftime('%m-%d %H:%M:%S')} {name}: {reason}\n")
    return ended


def allowed(slots):
    """The number of jobs that may run at the moment."""
    try:
        return max(1, int((ROOT / "slots").read_text()))
    except (OSError, ValueError):
        return slots


def main(panel, count, slots, workers):
    rows = json.loads((panel / "panel.json").read_text())["panel"]
    atoms = {r["name"]: r["atoms"] for r in rows}
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    running, seen, errors, ended, last = {}, {}, Counter(), 0, ""

    def say(text):
        nonlocal last
        if text != last:
            print(time.strftime("%m-%d %H:%M"), text, flush=True)
        last = text

    while True:
        ended += end_crashed(running, seen)
        for name, (kind, process) in list(running.items()):
            if process.poll() is not None:
                del running[name]
                errors[name] += state(name) == kind  # the script itself ended without a result
                if errors[name] > 2:
                    say(f"a {kind} job ended three times without a result, see the logs")
                    return 1
        refused = sum(state(r["name"]) == "refused" for r in rows)
        used = [r["name"] for r in rows[: count + refused]]
        states = {n: state(n) for n in used}
        good = [n for n in used if states[n] != "refused"]
        order = sorted((n for n in good if n not in running), key=lambda n: -atoms[n])
        waiting = [(kind, n) for kind in ("crest", "search") for n in order if states[n] == kind]
        for kind, name in waiting[: max(0, allowed(slots) - len(running))]:
            running[name] = kind, start(kind, name, panel, workers)
        jobs = Counter(kind for kind, _ in running.values())
        budgets, finished = (sum(states[n] in s for n in good) for s in (("search", "done"), ("done",)))
        say(
            f"CREST {budgets} of {len(good)} finished, {refused} refused, {ended} crashed runs ended"
            f" | searches {finished} finished | running: {jobs['crest']} CREST, {jobs['search']} searches"
        )
        if not running:
            break
        time.sleep(PAUSE)
    if len(good) < count:
        say(f"only {len(good)} complexes, no reserve left")
    say("scoring")
    code = finish("m9_compare.py", "verify", "verify", panel, 4 * slots, *good)
    scored = sum((ROOT / "verified" / f"{n}.json").exists() for n in good)
    say(f"scored {scored} of {len(good)}, exit code {code}")
    for script, log, arguments in (
        ("m9_compare.py", "table", ("table", panel, ROOT / "coverage.csv", *used)),
        ("m10_bonds.py", "bonds", (panel, *used)),
        ("m10_exposure.py", "exposure", (panel, ROOT / "without-error.csv", *good)),
    ):
        if not code:
            code = finish(script, log, *arguments)
            say(f"{log} written, exit code {code}")
    return code


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve(), *map(int, sys.argv[2:5])))
