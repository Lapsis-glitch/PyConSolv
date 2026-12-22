# Experimental conformer search

From the checkout root in a compatible Linux Python environment, install with
`python -m pip install -e . pytest` or set `PYTHONPATH=$PWD/src` if dependencies are already present.
Run the primary experiment and scaling controls with one command.

```bash
python tools/benchmark_sampling.py --systems hexane octane butane decane --seeds 10 --attempts 32 --output runs/review
```

Repeat the identical command to resume. The manifest checks the base revision, sampler and runner digest, arguments, hardware and package versions. Use a fresh directory after changing any of them. A completed system/seed block includes all methods in randomized order and is saved by atomic rename. Interrupted blocks rerun. Keep the JSON files for full precision structures. SDF rounds coordinates. For the post hoc paired covariance check and independent primary recall audit, run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/audit_sampling.py runs/review
```

Run tests with `python -m pytest -q -rs`. The two tools assume the checkout root. The sampler uses the existing one-based acyclic rotor selector and converts quartets to zero-based indices. RDKit handles the downstream atom mask. No legacy MD, QM or CLI workflow calls this API.

## Scope and conventions

Use explicit-H n-alkanes with carbons in backbone order. Only these chains have the assumed heavy-atom automorphisms of identity and reversal. The tetrahedral stereo check is for specified centers. There is no general stereo-aware ligand matcher or E/Z guard. MMFF94 never changes the graph. The geometry screen rejects nonbonded distances below 0.65 times summed covalent radii and bonded distances outside 0.65 to 1.35 times that sum. This is a coarse overlap screen. Inspect high initial energies. All arms use fresh force fields, 1000 iterations, force and energy tolerances 1e-6 and 1e-10, finite energies, successful termination, and maximum final absolute gradient component at most 1e-3 kcal/mol/Å. The same rules apply to grid starts.

The curvature API consumes an unweighted atom-major Cartesian energy Hessian at the exact supplied geometry and atom map. Specify the actual source and units. Do not supply partial optimizations or capped regions. No persistent Hessian cache is used. SVD and metric rank thresholds are relative 1e-9. Eigenvalues within 1e-7 of zero are dropped and negative values below that tolerance abort proposals. Validation compares 1e-4 and 2e-4 Å stencils and three random directions per space at three steps. All torsional modes use 60° expected RMS before wrapping, with zero floor. Soft retains the lowest ceil(d/2) positive modes. Cartesian RMS targets are 0.35 and 0.70 Å before a common 1 Å per-atom cap. ETKDGv3 has one embedding iteration, no pruning, no external retries. Each arm starts from its own trans reference or the graph.

## Reading the files

- Use the first 32 attempts per arm for fixed-count results. Faster runs continue until all support the same 50 ms warm horizon. These extra attempts affect only time comparisons. RNG streams pair seed, carbon count and attempt. Eigenvector sign changes can change individual draws between numerical libraries.
- Online deduplication retains the lowest-energy geometry within 0.25 Å of a representative. Offline scoring clusters low-energy structures greedily in energy order at each threshold and uses maximum bipartite matching. The nearest reference in attempts.csv is diagnostic. The matching determines recall. No starting structure is free. Boundary flags mark torsions within 5° of a sector edge.
- Cold time includes setup, reference construction where needed, Hessian and eigensolves, generation, screening, relaxation and online identity. Warm time subtracts all setup. Grid, validation, offline scoring and disk writes are outside both clocks. Setup counts are repeated per row and must be charged once. Energy and gradient counters describe explicit calls only. RDKit optimizer internals are unknown.
- summary.csv and paired_summary.csv give means, sample SD and unadjusted two-sided 95% Student intervals over seeds. These descriptive intervals can cross physical bounds. by_seed.csv and paired.csv retain individual contrasts. median_10pct.csv uses Kaplan–Meier estimates with censoring at the fixed attempt budget. Empty medians mean survival never fell to one half.

## 1,4-butanediol follow-up

Use a fresh output directory and run these commands from the checkout root with the same environment.

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/diol.py runs/diol
python tools/score_diol.py runs/diol
python tools/audit_diol.py runs/diol
```

The diol runner adds the two terminal H–O torsions only for this system. It builds the extended and folded parents by relaxing fixed staggered targets. The primary metric includes OH hydrogen positions and permits reversal of the entire H–O–C–C–C–C–O–H path under proper rotations. The audit uses a shifted six-angle grid. The primary grid stays fixed. Use the same command to resume a run with unchanged code and environment.

The diol follow-up also rebuilds the force field at returned coordinates before reporting final energy and gradient. This changes the source digest relative to the original alkane run. Its original molecule.py is archived under runs/review/original. Use a new directory for new alkane runs.

## Matched-amplitude diol experiment

After the diol grid and shifted-grid audit above, run from the checkout root in the same environment.

```bash
python tools/diol_amplitude.py runs/diol runs/amplitude
python tools/score_amplitude.py runs/amplitude
```

The runner freezes the original 46 representatives plus the four additional shifted-grid minima before any trial. Repeating the first command verifies the manifest and resumes at complete seed blocks. The scorer reconstructs budget-specific one-to-one RMSD recall and checks it against periodic labels. In the CSVs, bb refers to the three backbone torsions, oh to both terminal hydroxyl torsions. The low level is 60° expected wrapped RMS. The high level is the rotor-specific wrapped RMS of three equally likely staggered targets. The continuous family uses wrapped normal increments. The discrete family mixes uniform absolute staggered targets with the closest target to obtain the prescribed second moment. Each arm uses the same five normal variates per attempt, transformed through the normal CDF for discrete sampling.

The primary comparison uses 100 ms cold. Use main_effects.csv for high minus low or discrete minus continuous averaged over the remaining factors within each seed. Use paired_summary.csv to hold those other factors fixed. All reported intervals use seeds as replicates. The high level changes the distribution of jump sizes and the probability of leaving a basin. The discrete low arm also favors the nearest staggered state. Equal RMS alone does not equate these distributions.

## M1.5 counted one-step screen

Run from the checkout root with the documented Linux environment. The frozen C4 input is runs/amplitude/reference.json from the matched-amplitude experiment above. Regenerate it first on a clean checkout. The C8 input is generated here. Use a fresh runs/m15 directory for changed protocols. Keep the 12-worker setting for reproducing this run. The scripts use one numerical thread per process.

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tools/m15_reference.py validate
python tools/m15_reference.py generate
python tools/m15_freeze.py
python tools/m15_screen.py
python tools/m15_analyze.py
python tools/m15_audit.py
python tools/m15_verify.py
python tools/m15_neighborhoods.py
python -m pytest -q -rs
```

Check validation results before generating the reference. Source and screen batches are atomic NPZ files and completed batches are reused. The two manifests protect source and trial configurations. The source manifest records the counted implementation and the screen manifest also fingerprints the frozen references. Offline analysis can be repeated independently. System-specific attempt CSVs point to raw coordinates by seed, arm and one-based attempt. A screen batch starting at offset 50 contains attempts 51 through 100. Source CSVs use zero-based offsets. SDF coordinates are rounded and JSON/NPZ stores full precision.

In this pilot, oracle means a fixed, externally supplied parent panel. Neither the oracle nor the controls adapt to discoveries. Charge every optimizer call, including failed relaxations and the fresh final energy/gradient pair. Costs in the charged sensitivity analysis include the mean-equivalent cost of screening, calibrated from median timings of seven local batches. All counted optimizer calls in this run were paired. No pure energy calls were needed. Initial parents are supplied free to all arms but enter recall only if generated. Offline matching and parent preparation are outside the gradient clock. The resulting matrices describe one-step search outcomes. They carry no kinetic or thermodynamic interpretation.

## M2 single confirmation

Use the M1.5 environment and frozen C8 JSON. This experiment depends on the internal SciPy 1.15.1 L-BFGS-B interface in tools/m2_optimizer.py. Test numerical parity before attempting another SciPy version. No change to package dependencies or the production CLI is required. The exact M2 environment and SHA-256 lock are recorded in runs/m2/lock.json. The protocol is in runs/m2/protocol.md. Keep the original run intact. On a clean reconstruction supply the frozen M1.5 c8_frozen.json and c8_calibration.json and copy the protocol to runs/m2 before freezing.

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tools/m2_pilot.py
python -m pytest -q -rs
python tools/m2_run.py freeze
python tools/m2_run.py run
python tools/m2_score.py
```

The freeze step is one-time. Run and score validate the locked files. Repeat run to resume incomplete trials from their deterministic seed and start. Scores can only be generated for a complete set. A changed input requires a new experiment. Copying an existing lock across machines may require preserving its paths. The original master seed and the five supplied structures are in the lock and starts.json. The four-arm design contains no policy tuning or interim efficacy analysis.

Raw trial NPZs record unrelaxed coordinates y, resulting coordinates x, convergence or rejection reason, charged cumulative cost, optimizer calls, parent and class IDs, energy, gradient residuals and stage times. Negative parent IDs indicate staggered restarts. Fixed controls maintain the same identity archive but never draw local proposals from it. Supplied coordinates are pre-relaxed and rechecked with a charged minimization at run start. Only generated discoveries are scored. A boundary-crossing attempt is retained but contributes no discovery after the budget. The budget variable uses gradient equivalents rather than seconds. Timings under parallel load cannot be interpreted as isolated single-core speedups.

Each score JSON contains the first charged discovery time for each merged class. IDs below the frozen merged class count use the reference index. Additional IDs are local to a run until merged across runs. trials.csv contains 400 complete results. The primary area is an average cumulative count across log budget. Ratios above 1 favor the archive. Guardrail intervals are computed on the count difference between archive and 90% of fixed. Native re-relaxation applies only to original discoveries, while the independent native replay uses a systematic 5% sample of unrelaxed proposals conditional on the original search path. The latter is descriptive and cannot simulate a different optimizer's feedback on archive selection.
