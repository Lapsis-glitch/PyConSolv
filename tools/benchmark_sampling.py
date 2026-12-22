"""One-thread M1 trial runner. Resume with the identical command."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse, sys, platform, json, hashlib, subprocess, itertools
from pathlib import Path
from time import perf_counter as clock
from importlib.metadata import version
import numpy as np
from rdkit import Chem
from PyConSolv.sampling.molecule import (
    System,
    reference,
    TARGETS,
    label,
    distances,
    Result,
)
from PyConSolv.sampling.modes import curvature, transform, propose

SYSTEMS = dict(butane=4, hexane=6, octane=8, decane=10)
METHODS = [
    "uniform",
    "staggered",
    "gaussian",
    "cart",
    "full",
    "soft",
    "etkdg",
    "cart70",
]
TIMES = [0.01, 0.025, 0.05]


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False, indent=1))
    temp.replace(path)


def system(name):
    return System(Chem.AddHs(Chem.MolFromSmiles("C" * SYSTEMS[name])))


def record(s, r):
    code, boundary = ("", False) if r.reason else label(s.angles(r.x))
    return dict(
        reason=r.reason,
        status="failed" if r.reason else "ok",
        initial=r.initial,
        energy=r.energy,
        residual=r.residual,
        converged=r.converged,
        label=code,
        boundary=boundary,
        x=None if r.reason else r.x.tolist(),
    )


def validation(s, r):
    x = r.x
    a, b = [curvature(s, x, h=h) for h in (1e-4, 2e-4)]
    C = np.linalg.inv(a.K)
    corr = C / np.sqrt(np.outer(C.diagonal(), C.diagonal()))
    errors = {}
    for domain, M, fn in [
        ("cart", a.H, lambda d: x + d.reshape(x.shape)),
        ("torsion", a.K, lambda d: s.rotate(x, d)),
    ]:
        for step in (1e-3, 3e-4, 1e-4):
            errs = []
            for v in np.random.default_rng(42).normal(size=(3, len(M))):
                v /= np.linalg.norm(v)
                fd = (
                    s.evaluate(fn(step * v)) + s.evaluate(fn(-step * v)) - 2 * r.energy
                ) / step**2
                errs.append(abs(fd / (v @ M @ v) - 1))
            errors[f"{domain}_{step}"] = max(errs)
    if max(errors.values()) > 1e-3:
        raise ValueError(errors)
    return dict(
        gradient_calls=12 * len(x),
        energy_calls=36,
        trans=record(s, r),
        atom_map=s.map,
        asymmetry=a.asymmetry,
        step_change=np.linalg.norm(a.H - b.H) / np.linalg.norm(a.H),
        relative_errors=errors,
        cart=a.cart[0].tolist(),
        torsion=a.torsion[0].tolist(),
        K=a.K.tolist(),
        correlation=corr.tolist(),
        metric_rank=len(a.torsion[0]),
        near_zero=[int(sum(abs(pair[0]) <= 1e-7)) for pair in (a.cart, a.torsion)],
    )


def grid(s, r):
    rows = []
    angles = s.angles(r.x)
    for targets in itertools.product(TARGETS, repeat=len(s.q)):
        x = s.rotate(r.x, targets - angles)
        rows.append(dict(targets=targets, **record(s, s.relax(x))))
    return rows


def trial(name, seed, method, count):
    start = clock()
    s = system(name)
    x = None if method == "etkdg" else reference(s).x
    t = clock()
    arm = "cart" if method == "cart70" else method
    A = None
    if arm in ("cart", "full", "soft"):
        c = curvature(s, x)
        A = transform(c.cart if arm == "cart" else c.torsion, soft=arm == "soft")
    ready = clock()
    reps = []
    energies = []
    rows = []
    i = 0
    while i < count or rows[-1]["warm_s"] < max(TIMES):
        i += 1
        begin = clock()
        rng = np.random.default_rng([seed, SYSTEMS[name], i])
        move = propose(s, x, arm, rng, A, 0.70 if method == "cart70" else 0.35)
        proposed = clock()
        r = Result(None, move.reason) if move.reason else s.relax(move.x)
        relaxed = clock()
        row = record(s, r)
        gid = ""
        if not r.reason:
            y = r.x[s.heavy]
            ds = distances(y, reps) if reps else np.array([])
            if len(ds) and ds.min() <= 0.25:
                j = int(ds.argmin())
                if r.energy < energies[j]:
                    reps[j], energies[j] = y, r.energy
            else:
                j = len(reps)
                reps.append(y)
                energies.append(r.energy)
            gid = f"{name}-{seed}-{method}-{j}"
        end = clock()
        row.update(
            system=name,
            seed=seed,
            method=method,
            attempt=i,
            parent="graph" if x is None else "trans",
            amplitude=move.amplitude,
            increments=move.increments,
            clipped=move.clipped,
            geometry_id=gid,
            reference_s=t - start,
            hessian_s=ready - t,
            setup_s=ready - start,
            proposal_s=proposed - begin,
            relax_s=relaxed - proposed,
            identity_s=end - relaxed,
            cumulative_s=end - start,
            warm_s=end - ready,
            setup_gradients=0 if A is None else 6 * len(x),
            retained=0 if A is None else A.shape[1],
            energy_calls=int(r.initial is not None) + int(r.energy is not None),
            gradient_calls=int(r.residual is not None),
        )
        rows.append(row)
    return rows


def checkpoint(path, compute):
    if path.exists():
        return json.loads(path.read_text())
    data = compute()
    save(path, data)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--systems", nargs="+", choices=SYSTEMS, default=["hexane", "octane"]
    )
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--attempts", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    seeds = list(range(4100, 4100 + args.seeds))
    files = sorted(Path("src/PyConSolv/sampling").glob("*.py")) + [
        Path(__file__),
        Path("setup.py"),
    ]
    config = dict(
        base=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_digest=hashlib.sha256(
            b"".join(p.read_bytes() for p in files)
        ).hexdigest(),
        python=sys.version,
        os=platform.platform(),
        cpu=next(
            line
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if "model name" in line
        ),
        versions={
            k: version(k)
            for k in [
                "numpy",
                "scipy",
                "rdkit",
                "pandas",
                "matplotlib",
                "parmed",
                "pytest",
            ]
        },
        command="python " + " ".join(sys.argv),
        systems=args.systems,
        seeds=seeds,
        attempts=args.attempts,
        methods=METHODS,
        times=TIMES,
        threads=1,
        units="A kcal/mol Da rad xyz atom-major",
        identity="alkane-v1 reversal only, proper heavy RMSD 0.25, nearest staggered",
        rng="default_rng([seed,nC,attempt]); order default_rng([nC,seed])",
        potential="MMFF94",
        floor=0,
        stencil=1e-4,
        svd_rtol=1e-9,
        etkdg_iterations=1,
        optimizer_calls="internal unknown",
        stages={},
    )
    path = root / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        config["stages"] = old["stages"]
        if config != old:
            raise ValueError("incompatible restart")
    save(path, config)
    for name in args.systems:
        s = system(name)
        r = reference(s)
        for stage, fn in [("validation", validation), ("grid", grid)]:
            p = root / f"{name}-{stage}.json"
            if not p.exists():
                t = clock()
                data = fn(s, r)
                config["stages"][p.stem] = clock() - t
                save(path, config)
                save(p, data)
        for seed in seeds:
            p = root / f"{name}-{seed}.json"

            def run():
                order = np.random.default_rng([SYSTEMS[name], seed]).permutation(
                    METHODS
                )
                return [
                    row
                    for m in order
                    for row in trial(name, seed, str(m), args.attempts)
                ]

            checkpoint(p, run)
            print(name, seed, flush=True)
    from analyze_sampling import analyze

    analyze(root)


if __name__ == "__main__":
    main()
