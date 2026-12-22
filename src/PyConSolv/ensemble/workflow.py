"""Restartable, stage-local ranking for small organic molecules."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import platform
import tempfile
import time
import subprocess

import numpy as np
from rdkit import Chem, rdBase

from PyConSolv.sampling import molecule
from . import backends
from .identity import Identity
from .search import Organic, direct_grid, grouped, load_molecule, promote, proposals


@dataclass(frozen=True)
class Options:
    smiles: str | None = None
    sdf: str | None = None
    proposals_sdf: str | None = None
    seed: int = 41
    attempts: int = 100
    policy: str = "energy"
    embed_fraction: float | None = None
    rmsd: float = 0.25
    merge_mirrors: bool = False
    refine: str = "none"
    solvent: str = "gas"
    limit: int = 20
    adaptive: bool = False
    diversity: float = 0.2
    rescue: int = 0
    direct_grid: int = 0
    dft: int = 0
    frequencies: bool = False
    workers: int = 1
    timeout: int = 3600
    retries: int = 0
    dft_start: str = "refined"
    xtb: str = "xtb"
    gxtb: str = "gxtb"
    orca: str = "orca"
    mace_python: str | None = None
    mace_model: str | None = None

    def validate(self):
        for key in (
            "seed",
            "retries",
            "attempts",
            "limit",
            "rescue",
            "direct_grid",
            "dft",
            "workers",
            "timeout",
        ):
            v = getattr(self, key)
            minimum = int(key in ("attempts", "workers", "timeout"))
            if type(v) is not int or v < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        if self.policy not in (
            "energy",
            "uniform",
            "etkdg",
            "flow",
            "mixture",
            "shuffled",
            "harmonic",
            "marginal",
            "resample",
        ) or self.solvent not in (
            "gas",
            *backends.SOLVENTS,
        ):
            raise ValueError("Invalid proposal policy or solvent")
        if self.dft_start not in ("source", "refined") or (
            self.dft_start == "source" and (self.refine == "none" or not self.dft)
        ):
            raise ValueError("Source restart requires an intermediate refinement and a DFT stage")
        if not (
            (self.embed_fraction is None or 0 <= self.embed_fraction <= 1)
            and 0 <= self.diversity <= 1
        ):
            raise ValueError("Fractions must be between zero and one")
        if self.refine == "none" and not self.dft and (self.solvent != "gas" or self.rescue):
            raise ValueError("Solvent and rescue require a refinement stage")
        if self.refine not in ("none", "gfn2", "mace", "gxtb"):
            raise ValueError("Unknown refinement method")
        if self.adaptive and (self.refine == "none" or self.rescue or self.direct_grid):
            raise ValueError(
                "Adaptive promotion requires a proxy refinement without rescue or direct grid"
            )
        if self.direct_grid and self.refine != "gfn2":
            raise ValueError("A direct grid requires --refine gfn2")
        if self.frequencies and self.refine not in ("gfn2", "gxtb"):
            raise ValueError(
                "--frequencies applies to xTB stages. ORCA always includes frequencies."
            )
        if self.refine == "none" and self.dft and self.rescue >= self.dft:
            raise ValueError("Direct DFT rescue must leave at least one regular DFT slot")


def _atomic(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


@contextmanager
def _lock(root):
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"Run directory already active: {root}") from e
        yield


def _fingerprint(options, stages):
    config = json.loads(json.dumps(asdict(options), default=str))
    if options.sdf:
        config["sdf_sha256"] = backends.digest(options.sdf)
    if options.proposals_sdf:
        config["proposals_sha256"] = backends.digest(options.proposals_sdf)
    files = list(Path(__file__).parent.glob("*.py")) + [
        Path(molecule.__file__),
        Path(molecule.__file__).parents[1] / "misc" / "torsions.py",
    ]
    return dict(
        config=config,
        stages=stages,
        python=platform.python_version(),
        numpy=np.__version__,
        rdkit=rdBase.rdkitVersion,
        code={f.name: backends.digest(f) for f in files},
    )


def _checksum(row):
    import hashlib

    return hashlib.sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _checkpoint(root, tag, meta, calculate):
    dest = root / "records" / (tag + ".json")
    if dest.exists():
        row = json.loads(dest.read_text())
        recorded = row.pop("checksum", None)
        if recorded != _checksum(row):
            raise ValueError(f"Damaged checkpoint for {tag}")
        if row.get("id") != tag or any(row.get(k) != v for k, v in meta.items()):
            raise ValueError(f"Inconsistent lineage for {tag}")
        return row
    t = time.perf_counter()
    result = calculate()
    row = dict(id=tag, **meta, **result, seconds=time.perf_counter() - t)
    _atomic(dest, dict(row, checksum=_checksum(row)))
    return row


def _refine(root, info, system, source, tag, raw, options, start=None):
    origin = start if start is not None else source
    x = origin["raw" if raw or (start is not None and source.get("rescue")) else "x"]

    def calculate():
        issue = system.validated(x)
        if issue:
            return dict(error="input_" + issue)
        # Reuse only completed JSON records. Never trust a partially written optimizer file.
        work = root / "jobs" / tag
        work.mkdir(parents=True, exist_ok=True)
        attempts = []
        for _ in range(options.retries + 1):
            folder = Path(tempfile.mkdtemp(dir=work, prefix="attempt-"))
            entry = dict(folder=folder.name)
            attempts.append(entry)
            begin = time.perf_counter()
            try:
                result = backends.optimize(folder, info, system.elements, x, options.timeout)
                reason = system.validated(result["x"])
                if reason:
                    return dict(error=reason, rejected=result, attempts=attempts)
                return dict(**result, attempts=attempts)
            except (ValueError, IndexError) as e:
                return dict(error=f"{type(e).__name__}: {e}", attempts=attempts)
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
                entry["error"] = f"{type(e).__name__}: {e}"
            finally:
                entry["seconds"] = time.perf_counter() - begin
        return dict(error=attempts[-1]["error"], attempts=attempts)

    return _checkpoint(
        root,
        tag,
        dict(
            parent=source["id"],
            geometry_source=origin["id"],
            coordinates_sha256=_checksum(x),
            method=info["method"],
            solvent=info["solvent"],
            rescue=raw or source.get("rescue", False),
        ),
        calculate,
    )


def _export(root, system, method, groups, records):
    path = root / (method + ".sdf")
    if groups:
        temp = path.with_suffix(".sdf.tmp")
        with Chem.SDWriter(str(temp)) as writer:
            for rank, row in enumerate(groups, 1):
                mol = system.at(row["x"])
                mol.SetProp("_Name", row["id"])
                props = dict(
                    method=method,
                    solvent=row["solvent"],
                    rank=rank,
                    energy_kcal_mol=row["energy"],
                    relative_kcal_mol=row["energy"] - groups[0]["energy"],
                    parent=row.get("parent"),
                    rescue=row.get("rescue", False),
                    lowest_cm=row.get("lowest_cm"),
                    members=" ".join(row["members"]),
                )
                for k, v in props.items():
                    if v is not None:
                        mol.SetProp(k, str(v))
                writer.write(mol)
        temp.replace(path)
    _atomic(root / (method + ".json"), groups)
    failures = [dict(id=r["id"], reason=r["error"]) for r in records if "error" in r]
    rescued = {r["id"] for r in records if r.get("rescue")}
    return dict(
        method=method,
        solvent=records[0]["solvent"],
        attempts=len(records),
        rescue_attempts=len(rescued),
        direct_grid_attempts=sum(str(r.get("parent", "")).startswith("grid-") for r in records),
        rescue_exclusive=sum(set(g["members"]) <= rescued for g in groups),
        failures=failures,
        accepted=len(records) - len(failures),
        distinct=len(groups),
        summed_seconds=sum(r["seconds"] for r in records),
        representatives=[r["id"] for r in groups],
    )


def run(output: str | Path, options: Options) -> dict:
    """Return a summary and write stage SDFs, manifest, job files and per-attempt JSON."""
    options.validate()
    mol = load_molecule(options)
    system = Organic(mol)
    identity = Identity(mol, options.rmsd, options.merge_mirrors)
    if options.direct_grid and not system.q:
        raise ValueError("No torsions available for a direct grid")
    levels = [] if options.refine == "none" else [options.refine]
    if options.dft:
        levels.append("orca")
    stages = [backends.describe(a, options, system.elements) for a in levels]
    root = Path(output).resolve()
    signature = _fingerprint(options, stages)
    with _lock(root):
        manifest = root / "manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != signature:
                raise ValueError(
                    "Inputs, software or settings changed. Use a new output directory."
                )
        elif any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("Output directory is not empty and has no run manifest")
        else:
            _atomic(manifest, signature)
        (root / "records").mkdir(exist_ok=True)
        _atomic(
            root / "molecule.json",
            dict(
                smiles=Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True),
                elements=system.elements,
                bonds=system.bonds,
                rotors=system.q,
                atom_index_base=0,
                atom_map=system.map,
                units={"x": "angstrom", "energy": "kcal/mol"},
                identity_atoms=system.identity_atoms,
            ),
        )
        summary = dict(stages=[], complete=False)

        def checkpoint(tag, meta, fn):
            return _checkpoint(root, tag, dict(method="mmff", solvent="gas", **meta), fn)

        initial = list(proposals(system, identity, options, checkpoint))
        groups = grouped(initial, identity)
        summary["stages"].append(_export(root, system, "mmff", groups, initial))
        if options.policy in ("flow", "mixture", "shuffled", "harmonic", "marginal", "resample"):
            models = [
                json.loads(path.read_text())
                for path in sorted((root / "records").glob("model-*.json"))
            ]
            summary["stages"][0].update(
                model_seconds=sum(r["seconds"] for r in models),
                model_batches=len(models),
                model_proposals=sum(r["proposal"] == options.policy for r in initial),
            )
        _atomic(root / "summary.json", summary)
        if not groups:
            raise RuntimeError("No valid MMFF conformer. See summary.json")
        original = {r["id"]: r for r in initial}
        template = next(r for r in initial if "energy" in r)
        for index, info in enumerate(stages):
            method = info["method"]
            reserve = options.rescue if index == 0 else 0
            limit = options.dft - reserve if method == "orca" else options.limit
            adaptive = options.adaptive and index == 0
            selected = [] if adaptive else promote(groups, limit, options.diversity, system)
            tasks = [(r, False) for r in selected]
            if reserve:
                # A pre-relaxation candidate can survive even if MMFF failed.
                raw = [
                    r
                    for r in initial
                    if "raw" in r and r["proposal"] != "supplied" and not system.validated(r["raw"])
                ]
                rng = np.random.default_rng([options.seed, 57611])
                picks = []
                for j in rng.permutation(len(raw)):
                    if all(not identity.equivalent(raw[j]["raw"], old["raw"]) for old in picks):
                        picks.append(raw[j])
                    if len(picks) == reserve:
                        break
                tasks.extend((r, True) for r in picks)
            if index == 0 and options.direct_grid:
                for proposal in direct_grid(system, template, options.seed, options.direct_grid):
                    _atomic(
                        root / "records" / (proposal["id"] + ".json"),
                        dict(proposal, checksum=_checksum(proposal)),
                    )
                    original[proposal["id"]] = proposal
                    tasks.append((proposal, True))

            def work(item):
                i, (source, is_raw) = item
                start = None
                if method == "orca" and options.dft_start == "source":
                    start = original[source["parent"]]
                return _refine(
                    root, info, system, source, f"{method}-{i:06}", is_raw, options, start
                )

            with ThreadPoolExecutor(options.workers) as pool:
                if adaptive:
                    from .adaptive import batches

                    def evaluate(batch):
                        first = len(tasks)
                        tasks.extend((r, False) for r in batch)
                        return list(pool.map(work, enumerate(tasks[first:], first)))

                    results = batches(groups, system, limit, evaluate)
                else:
                    results = list(pool.map(work, enumerate(tasks)))
            groups = grouped(results, identity)
            summary["stages"].append(_export(root, system, method, groups, results))
            _atomic(root / "summary.json", summary)
            if not groups:
                raise RuntimeError(f"No valid {method} conformer. See summary.json")
        summary.update(complete=True, final_sdf=summary["stages"][-1]["method"] + ".sdf")
        _atomic(root / "summary.json", summary)
        return summary
