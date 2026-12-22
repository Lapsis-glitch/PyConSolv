"""Factorial wrapped-amplitude experiment on the frozen diol reference."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
import platform
import subprocess
import sys
from itertools import product
from pathlib import Path
from time import perf_counter as clock

import numpy as np
from rdkit import rdBase
from scipy import __version__ as scipy_version
from scipy.optimize import brentq
from scipy.special import ndtr

from benchmark_sampling import checkpoint, save
from diol import PARENTS, describe, diol, start
from PyConSolv.sampling.molecule import TARGETS, distances, wrap

SEEDS = list(range(8300, 8320))
ARMS = list(product(("continuous", "discrete"), ("low", "high"), ("low", "high")))
TIMES = [.025, .05, .1]
N = 32


def wrapped_moment(sigma):
    """E[wrap(sigma Z)^2] from the Fourier series of x² on [-pi,pi]."""
    k = np.arange(1, 21)
    return np.pi**2 / 3 + 4 * np.sum((-1.)**k * np.exp(-.5 * (k*sigma)**2) / k**2)


def settings(angles, family, backbone, hydroxyl):
    delta = np.sort(wrap(TARGETS[None, :] - angles[:, None]), axis=1)
    high = np.mean(delta**2, axis=1)
    levels = np.array([hydroxyl, backbone, backbone, backbone, hydroxyl])
    target = np.where(levels == 'low', (np.pi / 3)**2, high)
    if family == "continuous":
        sigma = np.array([brentq(lambda z: wrapped_moment(z)-v, .8, 5.) for v in target])
        return np.sqrt(target), sigma, None
    if family != "discrete":
        raise ValueError(family)
    # Mix the nearest absolute staggered target with the uniform three-state draw.
    nearest = np.argmin(abs(delta), axis=1)
    floor = np.min(delta**2, axis=1)
    mixing = (target - floor) / (high - floor)
    if np.any((mixing < 0) | (mixing > 1)):
        raise ValueError("unattainable amplitude")
    prob = np.repeat(mixing[:, None] / 3, 3, axis=1)
    prob[np.arange(5), nearest] += 1 - mixing
    return np.sqrt(target), delta, prob


def draw(params, z):
    _, scale, prob = params
    if prob is None:
        return wrap(scale * z)
    u = ndtr(z)
    i = (u >= prob[:, 0]).astype(int) + (u >= prob[:, :2].sum(axis=1))
    return scale[np.arange(5), i]


def trial(parent, targets, seed, arm):
    t0 = clock()
    s = diol()
    r = s.relax(start(s, targets))
    if r.reason:
        raise ValueError(r.reason)
    x = r.x
    built = clock()
    params = settings(s.angles(x), *arm)
    ready = clock()
    rows, reps, energies = [], [], []
    while len(rows) < N or rows[-1]["warm"] < max(TIMES):
        i = len(rows)+1
        begin = clock()
        z = np.random.default_rng([seed, 1405, i]).standard_normal(5)
        inc = draw(params, z)
        y = s.rotate(x, inc)
        proposed = clock()
        result = s.relax(y)
        relaxed = clock()
        row = describe(s, result)
        gid = None
        if not result.reason:
            xyz = result.x[s.path]
            d = distances(xyz, reps) if reps else []
            if len(d) and min(d) <= .25:
                gid = int(np.argmin(d))
                if result.energy < energies[gid]:
                    reps[gid], energies[gid] = xyz, result.energy
            else:
                gid = len(reps)
                reps.append(xyz)
                energies.append(result.energy)
        end = clock()
        row.update(parent=parent, family=arm[0], bb=arm[1], oh=arm[2],
                   seed=seed, attempt=i, geometry=gid, increments=inc.tolist(),
                   target=params[0].tolist(), cold=end-t0, warm=end-ready, setup=ready-t0,
                   calibration=ready-built, proposal=proposed-begin,
                   relaxation=relaxed-proposed, identity=end-relaxed)
        rows.append(row)
    return rows


def frozen_reference(source):
    s = diol()
    refs, xyz = [], []
    for name in ("grid", "dense"):
        data = json.loads((source / (name+".json")).read_text())
        if name == "grid":
            cut = min(r["energy"] for r in data if not r["reason"]) + 3
            parents = {p: data[j]["targets"] for p, j in PARENTS.items()}
        for r in sorted((r for r in data if not r["reason"] and r["energy"] <= cut),
                        key=lambda r: r["energy"]):
            y = np.array(r["x"])[s.path]
            if not xyz or min(distances(y, xyz)) > .25:
                refs.append(r)
                xyz.append(y)
    if len(refs) != 50:
        raise ValueError("expected the frozen 50-minimum union")
    return dict(cut=cut, parents=parents, refs=refs)


def run(source, root):
    root.mkdir(exist_ok=True, parents=True)
    files = [Path(__file__), Path("tools/diol.py"), Path("tools/benchmark_sampling.py"),
             *sorted(Path("src/PyConSolv/sampling").glob("*.py")),
             source/"grid.json", source/"dense.json"]
    manifest = dict(command="python "+" ".join(sys.argv), seeds=SEEDS, times=TIMES,
                    attempts=N, arms=[list(a) for a in ARMS], threads=1,
                    base=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                    sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    python=sys.version, os=platform.platform(), numpy=np.__version__,
                    scipy=scipy_version, rdkit=rdBase.rdkitVersion,
                    cpu=next(a for a in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in a),
                    primary="100 ms cold, 50-minimum union, OH-inclusive 0.25 A proper reversal RMSD",
                    model="MMFF94 kcal/mol A rad; low 60 deg wrapped RMS; high uniform staggered second moment",
                    rng="default_rng([seed,1405,attempt]) paired five normal draws")
    path = root/"manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("incompatible restart")
    save(path, manifest)
    ref = checkpoint(root/"reference.json", lambda: frozen_reference(source))
    for seed in SEEDS:
        def block():
            order = list(product(PARENTS, ARMS))
            np.random.default_rng(seed).shuffle(order)
            return [r for p,a in order for r in trial(p, ref["parents"][p], seed, a)]
        checkpoint(root/f"seed-{seed}.json", block)
        print(seed, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
