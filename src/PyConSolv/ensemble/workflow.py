"""Restartable, stage-local ranking for small organic molecules."""

from __future__ import annotations

from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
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
from .complexes import Complex, ComplexIdentity, load_complex, write_structures
from .identity import Identity
from .search import Organic, direct_grid, grouped, load_molecule, promote, proposals
from .surface import engine

KT = 0.592484  # kcal/mol at 298.15 K
NOTES = "also_bound", "stretched"  # methods of Complex that name bonds to a metal which the user should check


@dataclass(frozen=True)
class Options:
    smiles: str | None = None
    sdf: str | None = None
    xyz: str | None = None
    charge: int = 0
    new_bonds: bool = True
    proposals_sdf: str | None = None
    seed: int = 41
    attempts: int = 100
    policy: str = "energy"
    embed_fraction: float | None = None
    rmsd: float = 0.25
    merge_mirrors: bool = True
    refine: str = "none"
    solvent: str = "gas"
    limit: int | None = None
    explore: int = 0
    window: float = 3.0
    adaptive: bool = False
    diversity: float = 0.2
    rescue: int = 0
    direct_grid: int = 0
    dft: int = 0
    dft_cores: int = 1
    dft_frequencies: bool = True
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
    explicit: float = 0.0
    topology: str | None = None
    frames: int = 10000
    groups: int = 3
    platform: str = "auto"
    openmm_python: str | None = None

    def slots(self):
        """Structures passed to the first refinement, 0 for all."""
        if self.limit is not None:
            return self.limit
        return 0 if self.explore else 20

    def validate(self):
        if self.limit is not None and (type(self.limit) is not int or self.limit < 0):
            raise ValueError("limit must be an integer >= 0")
        for key in (
            "seed",
            "retries",
            "attempts",
            "explore",
            "rescue",
            "direct_grid",
            "dft",
            "dft_cores",
            "workers",
            "timeout",
        ):
            v = getattr(self, key)
            minimum = int(key in ("attempts", "dft_cores", "workers", "timeout"))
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
                "--frequencies applies to xTB stages. ORCA includes them by default."
            )
        if not (np.isfinite(self.window) and 0 < self.window <= 10):
            raise ValueError("The energy window must be between 0 and 10 kcal/mol")
        if self.explore:
            if self.refine not in ("gfn2", "gxtb"):
                raise ValueError("--explore searches on an xTB surface. Add --refine gfn2 or gxtb.")
            if self.policy != "energy" or self.embed_fraction is not None:
                raise ValueError(
                    "--explore has its own proposals. Drop --policy and --embed-fraction."
                )
            if self.adaptive or self.rescue or self.direct_grid or self.proposals_sdf:
                raise ValueError(
                    "--explore cannot be combined with adaptive promotion, rescue, a direct grid "
                    "or external proposals"
                )
            if self.limit is not None and not self.frequencies:
                raise ValueError("--limit has no effect with --explore, except with --frequencies")
            if self.dft_start == "source":
                raise ValueError("--explore only passes on refined structures")
            if self.attempts != Options.attempts:
                raise ValueError("--attempts has no effect with --explore")
        if self.explicit:
            if not np.isfinite(self.explicit) or self.explicit < 0:
                raise ValueError("The explicit-solvent simulation needs a positive time in ns")
            if self.solvent == "gas" or (self.refine == "none" and not self.dft):
                raise ValueError("--explicit needs a solvent and a refinement stage")
            if type(self.groups) is not int or not 1 <= self.groups <= 8:
                raise ValueError("Choose one to eight groups of copies")
            if type(self.frames) is not int or self.frames < 0:
                raise ValueError("The number of frames must be an integer >= 0")
            if bool(self.topology) != bool(self.xyz):
                raise ValueError("--explicit needs --topology for a complex, and only then")
            if self.charge:
                raise ValueError("--explicit only applies to neutral complexes")
        if not self.dft and (self.dft_cores > 1 or not self.dft_frequencies):
            raise ValueError("--dft-cores and --no-dft-frequencies only apply to --dft")
        if self.refine == "none" and self.dft and self.rescue >= self.dft:
            raise ValueError("Direct DFT rescue must leave at least one regular DFT slot")
        if type(self.charge) is not int or (self.charge and not self.xyz):
            raise ValueError("The charge is an integer and only applies to complexes from --xyz")
        if not self.new_bonds and not self.xyz:
            raise ValueError("--no-new-bonds only applies to complexes from --xyz")
        if self.xyz and not (self.explore and self.refine in ("gfn2", "gxtb")):
            raise ValueError("Metal complexes need --explore and --refine gfn2 or gxtb")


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
    config["explicit"] = bool(options.explicit)  # a longer simulation continues the shorter one
    if options.sdf:
        config["sdf_sha256"] = backends.digest(options.sdf)
    if options.xyz:
        config["xyz_sha256"] = backends.digest(options.xyz)
    if options.topology:
        config["topology_sha256"] = backends.digest(options.topology)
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


def _same_results(one, other):
    """Compare two fingerprints. Only the number of workers may differ, which changes no result."""

    def decisive(signature):
        config = signature.get("config", {})
        return dict(signature, config={k: v for k, v in config.items() if k != "workers"})

    return decisive(one) == decisive(other)


def _checksum(row):
    import hashlib

    return hashlib.sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _checkpoint(root, tag, meta, calculate):
    dest = root / "records" / (tag + ".json")
    if dest.exists():
        try:
            row = json.loads(dest.read_text())
        except json.JSONDecodeError as e:
            raise ValueError(f"Damaged checkpoint for {tag}") from e
        recorded = row.pop("checksum", None)
        if recorded != _checksum(row):
            raise ValueError(f"Damaged checkpoint for {tag}")
        if row.get("id") != tag or any(row.get(k) != v for k, v in meta.items()):
            raise ValueError(f"Inconsistent lineage for {tag}")
        return row
    t = time.perf_counter()
    result = calculate()
    # A crash or timeout says nothing about the structure. Leave it for the next resume.
    transient = result.pop("transient", False)
    row = dict(id=tag, **meta, **result, seconds=time.perf_counter() - t)
    if not transient:
        _atomic(dest, dict(row, checksum=_checksum(row)))
    return row


def _named(system, identity, x):
    """A structure and why it is not a conformer of the input. The reason is empty if it is one.

    Equivalent atoms can have changed places, for example two arms of a ligand of which only one is
    bound. The structure then gets the numbering of the input.
    """
    reason = system.validated(x)
    other = identity.relabelled(x) if reason else None
    return (x, reason) if other is None else (other.tolist(), "")


def _displaced(system, identity, saddle):
    """Starts 0.4 angstrom (largest atomic shift) to either side of a saddle point."""
    if saddle.mode is None:
        return
    step = 0.4 * saddle.mode / np.linalg.norm(saddle.mode, axis=1).max()
    for sign in (1, -1):
        x, reason = _named(system, identity, saddle.x + sign * step)
        if not reason:
            yield sign, np.asarray(x)


def _refine(root, info, system, identity, source, tag, raw, options, start=None):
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

        def optimize(begin_at, **note):
            """One optimizer call in a fresh directory, noted in attempts whatever happens."""
            folder = Path(tempfile.mkdtemp(dir=work, prefix="attempt-"))
            entry = dict(folder=folder.name, **note)
            attempts.append(entry)
            begin = time.perf_counter()
            try:
                return backends.optimize(folder, info, system.elements, begin_at, options.timeout)
            except backends.SaddlePoint as e:
                entry["saddle_cm"] = e.lowest
                raise
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
                entry["error"] = f"{type(e).__name__}: {e}"
                raise
            finally:
                entry["seconds"] = time.perf_counter() - begin

        def settle(saddle):
            """Leave a saddle point along its lowest mode. Re-raise it if neither side works."""
            for sign, start_x in _displaced(system, identity, saddle):
                try:
                    return optimize(start_x, displaced=sign)
                except backends.SaddlePoint:
                    continue
            raise saddle

        for _ in range(options.retries + 1):
            try:
                try:
                    result = optimize(x)
                except backends.SaddlePoint as e:
                    result = settle(e)
                named, reason = _named(system, identity, result["x"])
                if reason:
                    return dict(error=reason, rejected=result, attempts=attempts)
                if named is not result["x"]:  # the files of the optimizer keep the old numbering
                    result = dict(result, x=named, renumbered=True)
                return dict(**result, attempts=attempts)
            except (ValueError, IndexError) as e:
                return dict(error=f"{type(e).__name__}: {e}", attempts=attempts)
            except (RuntimeError, OSError, subprocess.TimeoutExpired):
                continue
        return dict(error=attempts[-1]["error"], attempts=attempts, transient=True)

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


def _explore(root, system, identity, info, options):
    """Search on the refinement surface. Returns classes in the window and a stage summary."""
    from .explore import Archive, explore

    def record(tag, meta, calculate):
        meta = dict(meta, method=info["method"], solvent=info["solvent"])
        return _checkpoint(root, tag, meta, calculate)

    state = explore(
        system,
        identity,
        info,
        seed=options.seed,
        window=options.window,
        budget=options.explore,
        attempts=0,
        workers=options.workers,
        timeout=options.timeout,
        record=record,
    )
    if not state.minima.rows:
        problem = f". The input itself has none ({state.input_problem})" if state.input_problem else ""
        raise RuntimeError(
            f"The search found no valid minimum with {state.relaxations} proposals and "
            f"{state.evaluations} evaluations{problem}"
        )
    rows = [state.minima.rows[i] for i in state.low()]
    # Two classes can still turn out to be one after one of them has got a lower structure. The limit for
    # the energy keeps conformers of almost the same shape, such as those with and without an agostic bond.
    groups = [
        dict(
            id=f"search-{k:06}",
            members=[f"search-{k:06}"],
            energy=row["energy"],
            x=np.asarray(row["x"]).tolist(),
            solvent=info["solvent"],
            proposal=row["origin"],
            seen=row["seen"],
            found_at=row["cost"],
            seconds=0.0,
        )
        for k, row in enumerate(rows)
    ]
    groups = grouped(groups, identity, Archive.TOLERANCE)
    stage = _export(root, system, identity, "search", groups, groups)
    changed = {
        kind: dict(count=row["count"], relative_kcal_mol=round(row["energy"] - groups[0]["energy"], 2))
        for kind, row in sorted(state.changed.items())
    }
    if changed:
        write_structures(
            root / "changed.xyz",
            system.elements,
            [np.array(state.changed[kind]["x"]) for kind in changed],
            [f"{row['relative_kcal_mol']:.2f} kcal/mol {kind}" for kind, row in changed.items()],
        )
    del stage["summed_seconds"]  # known only for separate jobs
    if state.input_energy is not None:
        stage["input_relative_kcal_mol"] = round(state.input_energy - groups[0]["energy"], 2)
    stage.update(
        surface=info["method"],
        engine=info.get("engine"),
        evaluations=state.evaluations,
        force_field_relaxations=state.relaxations,
        operators=state.operators,
        lost=state.lost,
        optimizations=state.optimizations,
        changed=changed,
        **(dict(input_problem=state.input_problem) if state.input_problem else {}),
        waiting=sum(map(len, state.queue.values())),
        history=state.history,
        found_in_second_half=state.late(),
    )
    return groups, stage


def _with_input(root, system, identity, selected, limit):
    """Candidates for DFT, the last of which is the input of a complex if it is not among them.

    The input often comes from DFT or a crystal. The method of the search can rank a complex so wrongly
    that this structure is not even in the energy window.
    """
    row = json.loads((root / "records" / "explore-input.json").read_text())
    minimum = None if "issue" in row else row.get("x")
    if limit < 2 or minimum and any(identity.equivalent(minimum, r["x"]) for r in selected):
        return selected
    return [*selected[: limit - 1], dict(id="input", x=system.input_xyz.tolist())]


def _all(pool, function, items):
    """Results in order. An error or interrupt stops the running optimizers at once."""
    futures = [pool.submit(function, item) for item in items]
    try:
        for f in wait(futures, return_when=FIRST_EXCEPTION).done:
            f.result()
        return [f.result() for f in futures]
    except BaseException:
        for f in futures:
            f.cancel()
        while wait(futures, timeout=0.2).not_done:
            backends.stop_all()
        raise


def _weigh(groups, identity):
    """Add degeneracy and Boltzmann weight at 298.15 K from the energies of this stage."""
    relative = np.array([g["energy"] for g in groups]) - min(g["energy"] for g in groups)
    copies = np.array([identity.degeneracy(np.asarray(g["x"])) for g in groups])
    weight = copies * np.exp(-relative / KT)
    for g, n, w in zip(groups, copies, weight / weight.sum()):
        g.update(degeneracy=int(n), weight=float(w))


def _export(root, system, identity, method, groups, records):
    path = root / (method + ".sdf")
    metal = isinstance(system, Complex)
    if metal:
        for row in groups:
            row.update({note: getattr(system, note)(row["x"]) for note in NOTES})
    if groups:
        _weigh(groups, identity)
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
                    degeneracy=row["degeneracy"],
                    weight=round(row["weight"], 6),
                    parent=row.get("parent"),
                    rescue=row.get("rescue", False),
                    lowest_cm=row.get("lowest_cm"),
                    **{note: ", ".join(row.get(note, ())) or None for note in NOTES},
                    members=" ".join(row["members"]),
                )
                for k, v in props.items():
                    if v is not None:
                        mol.SetProp(k, str(v))
                writer.write(mol)
        temp.replace(path)
        if metal:  # not every program reads metals from SDF
            low, structures = groups[0]["energy"], [row["x"] for row in groups]
            text = [
                ", ".join([f"{row['energy'] - low:.4f} kcal/mol {row['id']}", *sum((row[n] for n in NOTES), [])])
                for row in groups
            ]
            write_structures(path.with_suffix(".xyz"), system.elements, structures, text)
    _atomic(root / (method + ".json"), groups)
    failures = []
    for r in records:
        if "error" in r:
            failures.append(dict(id=r["id"], reason=r["error"]))
            if r.get("parent") == "input":
                failures[-1]["input"] = True
            if groups and "rejected" in r:  # it ended in another compound
                relative = r["rejected"]["energy"] - groups[0]["energy"]
                failures[-1]["relative_kcal_mol"] = round(relative, 2)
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
        **({note: sum(bool(row[note]) for row in groups) for note in NOTES} if metal else {}),
        summed_seconds=sum(r["seconds"] for r in records),
        representatives=[r["id"] for r in groups],
    )


def setup(options):
    """The molecule of a run and the rule that decides which of its geometries are equal."""
    if options.xyz:
        if options.smiles or options.sdf:
            raise ValueError("Choose exactly one of smiles, sdf or xyz")
        system = Complex(load_complex(options.xyz, options.charge), options.new_bonds)
        return system, ComplexIdentity(system, options.rmsd, options.merge_mirrors)
    mol = load_molecule(options)
    return Organic(mol), Identity(mol, options.rmsd, options.merge_mirrors)


def run(output: str | Path, options: Options) -> dict:
    """Return a summary and write stage SDFs, manifest, job files and per-attempt JSON."""
    options.validate()
    system, identity = setup(options)
    if options.direct_grid and not system.q:
        raise ValueError("No torsions available for a direct grid")
    if options.explicit and options.topology:
        from PyConSolv.refinement.topology import atom_order

        atom_order(system, options.topology)  # find mistakes before the search
    levels = [] if options.refine == "none" else [options.refine]
    if options.dft:
        levels.append("orca")
    stages = [backends.describe(a, options, system.elements) for a in levels]
    if options.explore:
        stages[0]["engine"] = engine(options.refine)
    root = Path(output).resolve()
    signature = _fingerprint(options, stages)
    with _lock(root):
        manifest = root / "manifest.json"
        if manifest.exists():
            if not _same_results(json.loads(manifest.read_text()), signature):
                raise ValueError(
                    "Inputs, software or settings changed. Use a new output directory."
                )
        elif any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("Output directory is not empty and has no run manifest")
        _atomic(manifest, signature)
        (root / "records").mkdir(exist_ok=True)
        _atomic(
            root / "molecule.json",
            dict(
                smiles=Chem.MolToSmiles(Chem.RemoveHs(system.source), isomericSmiles=True),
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

        broad = None  # classes of the first external stage. A later one may only refine a few.
        tolerance = np.inf  # the route through MMFF94 merges structures by their shape alone
        if options.explore:
            from .explore import Archive

            tolerance = Archive.TOLERANCE
            initial, stage = _explore(root, system, identity, stages[0], options)
            groups = initial
            if not options.frequencies:  # nothing is left to do on the surface of the search
                broad, stages = groups, stages[1:]
        else:
            initial = list(proposals(system, identity, options, checkpoint))
            groups = grouped(initial, identity)
            stage = _export(root, system, identity, "mmff", groups, initial)
        summary["stages"].append(stage)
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
            limit = options.dft - reserve if method == "orca" else options.slots()
            adaptive = options.adaptive and index == 0
            # DFT is too expensive to optimize a conformer twice or to lose one for its numbering.
            rule = identity.widened() if method == "orca" else identity
            if rule is not identity:
                groups = grouped(groups, rule, tolerance)
            # A search on the same surface leaves no reason to keep slots for diversity.
            diversity = 0 if options.explore and method != "orca" else options.diversity
            selected = [] if adaptive else promote(groups, limit, diversity, system)
            if options.xyz and method == "orca":
                selected = _with_input(root, system, rule, selected, limit)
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
                    root, info, system, rule, source, f"{method}-{i:06}", is_raw, options, start
                )

            with ThreadPoolExecutor(options.workers) as pool:
                if adaptive:
                    from .adaptive import batches

                    def evaluate(batch):
                        first = len(tasks)
                        tasks.extend((r, False) for r in batch)
                        return _all(pool, work, enumerate(tasks[first:], first))

                    def chosen(k, choose):
                        # Later batches depend on earlier results, which a resume may improve.
                        meta = dict(method=method)
                        return _checkpoint(
                            root, f"{method}-batch-{k:06}", meta, lambda: dict(ids=choose())
                        )["ids"]

                    results = batches(groups, system, limit, evaluate, chosen)
                else:
                    results = _all(pool, work, enumerate(tasks))
            groups = grouped(results, rule, tolerance)
            stage = _export(root, system, rule, method, groups, results)
            own = {r["id"] for r in results if r.get("parent") == "input"}
            for g in groups:
                if own & set(g["members"]):
                    stage["input_conformer"], stage["input_only"] = g["id"], own == set(g["members"])
                    stage["input_relative_kcal_mol"] = round(g["energy"] - groups[0]["energy"], 2)
            summary["stages"].append(stage)
            _atomic(root / "summary.json", summary)
            if not groups:
                raise RuntimeError(f"No valid {method} conformer. See summary.json")
            broad = broad or groups
        if options.explicit:
            from PyConSolv.refinement.explicit import weigh

            stage = weigh(
                root,
                system,
                identity,
                broad,
                solvent=options.solvent,
                nanoseconds=options.explicit,
                topology=options.topology,
                frames=options.frames,
                groups=options.groups,
                seed=options.seed,
                platform=options.platform,
                python=options.openmm_python,
            )
            summary["stages"].append(stage)
        summary.update(complete=True, final_sdf=summary["stages"][-1]["method"] + ".sdf")
        _atomic(root / "summary.json", summary)
        return summary
