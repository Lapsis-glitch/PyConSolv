# Multilevel conformer discovery

This experimental Ubuntu/WSL workflow searches one neutral organic molecule and exports separate ranked ensembles for each energy model. The existing `pyconsolv` command still prepares and runs the legacy explicit-solvent workflows, including metal complexes. Use the new command for small-molecule discovery. It does not estimate equilibrium populations.

## Start from a checkout

Use the Python environment that contains RDKit, NumPy, SciPy and the project dependencies. From the repository root, run

```bash
export PYTHONPATH="$PWD/src"
python -m PyConSolv.ensemble --smiles OCCO --attempts 50 --output runs/eg-search
```

Open `runs/eg-search/mmff.sdf` in a molecular viewer. The first structure is the lowest-energy MMFF94 representative. The file contains explicit hydrogens, ranks, relative energies in kcal/mol, and source identifiers. After installing this checkout or its wheel in a dedicated environment, `pyconsolv-ensemble` provides the same commands. A pre-existing 1.1 installation will not have this entry point.

To promote up to four MMFF conformers into implicit water, spend up to two additional GFN2-xTB attempts on original geometries, and refine one candidate with DFT, use

```bash
module load orca/6.0.0 xtb/6.7.1
python -m PyConSolv.ensemble --smiles OCCO --attempts 24 --seed 41 \
    --refine gfn2 --limit 4 --rescue 2 --frequencies --solvent water \
    --dft 1 --workers 2 --output runs/eg-solution
```

The example requires local licensed ORCA and xTB installations. Substitute executable paths with `--orca` and `--xtb` if needed. The output stages are MMFF94 in vacuum, GFN2-xTB with ALPB water, and r²SCAN-3c with CPCM water. Each ORCA job includes a frequency calculation. Large jobs can take considerable time and disk space. A value of zero for `--dft` disables the DFT stage. The workflow never submits external jobs.

## Which route should I use?

| Route | Options | Meaning |
| --- | --- | --- |
| Local screening | No extra options | MMFF94 optimization in vacuum |
| Independent baseline | `--policy etkdg` | Each attempt starts with a new ETKDGv3 embedding except the supplied input |
| Uniform archive | `--policy uniform` | Uniform draws from currently eligible parents |
| GFN2-xTB | `--refine gfn2` | Vacuum or ALPB water/chloroform |
| g-xTB | `--refine gxtb --gxtb /path/to/xtb` | Separate xTB build with the `--gxtb` flag, vacuum only |
| MACE-OFF23 | `--refine mace --mace-python /path/to/python --mace-model /path/to/trusted.model` | Separate ASE, PyTorch and MACE environment, CPU double precision, vacuum only |
| Direct DFT | `--dft 3` | Up to three MMFF representatives to ORCA, optionally CPCM water/chloroform |
| Sequential DFT | `--refine gfn2 --dft 3` | ORCA starts from the selected GFN2 geometries |
| Proxy ranking | `--refine gxtb --gxtb /path/to/xtb --dft 3 --dft-start source` | ORCA starts from each selected representative's original geometry, after the intermediate stage has merged duplicates |

The last route is not identical to the M3 ranking experiment. That experiment retained every original source for scoring, including ones whose proxy geometries coalesced. There is no implicit mixing of vacuum proxy energies and solvent energies. A request to apply a solvent to MACE or g-xTB fails. Loads of MACE model files can execute Python code. Only use trusted weights trained for the relevant chemistry.

## Input and sampling

- Supply either `--smiles` or `--sdf` with a single 3D molecule. Supported elements are H, C, N, O, F, P, S, Cl, Br and I, subject to MMFF94 and backend coverage. The neutral closed-shell graph must be connected and fully specified for supported stereochemistry. Salts, radicals, unassigned potential stereo, isotopes, aromatic biaryl axes and cumulated double bonds are rejected. There is no general axial, helical or coordination stereo support.
- Optionally pass `--proposals-sdf` with a file of externally generated candidate geometries. This allows proposals from a flow model or another generator without adding a model-training dependency. Supply 3D records with explicit H, identical atom ordering, connectivity and bond orders. Candidates count toward `--attempts`. A supplied initial SDF uses the first attempt. External candidates follow, and the remaining attempts use the configured policy. Use the exported SDF as the atom-order template.
- A SMILES run begins with seeded ETKDGv3. The default energy policy makes a staggered draw on the pinned initial minimum with probability 0.2, samples a uniformly chosen eligible parent with probability 0.2 and chooses by exp(−ΔE/0.75) with probability 0.6. Local moves use independent Gaussian increments with 60° standard deviation before wrapping. Only parents within 3 kcal/mol of the best observed MMFF energy are eligible. This window does not delete representatives or impose a hard cutoff on promotion.
- Independent embedding precedes archive draws with probability `--embed-fraction`, default 0.3 for molecules with rings and 0 otherwise. Systems without usable torsions always re-embed. Ring sampling is heuristic. The rotor rule skips amides and adds available terminal OH and SH torsions. No minimum-count guarantee is made.
- The identity test uses proper rotations, graph symmetries, heavy atoms, polar H, an X–H angle guard and a pyramidal inversion check. The default RMSD threshold is 0.25 Å. More than 512 graph mappings fails explicitly. The optional `--merge-mirrors` requires acyclic molecules without detected potential stereo. Duplicate membership counts are search history and do not determine degeneracy.
- `--limit` caps intermediate promotions (default 20, zero for all). Within a capped stage, `--diversity` reserves a fraction of slots for farthest-first selection on atom-indexed internal distances. The default 0.2 rounds down, with at least one energy-selected source. Use zero for pure energy ranking. The diversity heuristic may select high-energy outliers.
- `--rescue N` reserves up to N independent pre-relaxation candidates at the first external stage, chosen without replacement from distinct valid raw geometries. This includes some starts that failed MMFF relaxation. It is an extra budget at an intermediate stage. For direct DFT it is part of the DFT cap and must leave a regular slot. Rescue defaults to zero because its benefit per promoted structure is not established. The number of eligible candidates can be smaller than the cap.

## Coverage-oriented direct branch

When missing a water-stabilized structure is costly, use the additive direct branch. A direct start sets absolute staggered torsions on the initial template and passes the resulting geometry straight to GFN2 without an intervening MMFF optimization. This tests a different starting basin. It does not merely widen the MMFF energy filter.

```bash
module load xtb/6.7.1
python -m PyConSolv.ensemble --smiles COCCO --attempts 48 --refine gfn2 \
    --limit 8 --direct-grid 27 --frequencies --solvent water --workers 4 \
    --output runs/methoxyethanol-coverage
```

Here, eight MMFF promotions remain available. Up to 27 additional GFN2 attempts cover the three-state combinations of the three active torsions. With more rotors, the budget samples without replacement from the 3^n tuples using the run seed. Invalid geometries use a slot. If all three options are requested, the first-stage upper bound is limit + rescue + direct-grid, with limit zero meaning all representatives. Only GFN2 supports the additional grid. Raw-grid and sampled-raw records both count as rescue attempts and the summary reports the grid subset. The DFT cap remains unchanged. DFT eligibility is shared across branches, so a small DFT cap can still filter out a direct hit.

Use this branch for coverage-oriented water work. It defaults to zero because it increases the number of calculations. The alternative random raw rescue route should not automatically replace a quarter of a small promotion budget. The validation panel found that substitution reduced average coverage. Neither route resolves ring changes by itself. See the [transfer pilot](m3-transfer.md).

## Results and resumption

The output directory must be new or match the existing manifest. Repeating the exact command resumes. Use a new directory for changed inputs, settings, code or executable digests. The run has a single-writer lock. Each optimization uses a fresh subdirectory, so partial calculations do not supply stale optimizer files.

| File | Contents |
| --- | --- |
| `manifest.json` | Requested settings, software versions, code, input, binary and model hashes as applicable |
| `molecule.json` | Atom indices, graph, rotor definitions and coordinate units |
| `records/*.json` | Atomic per-attempt checkpoints with checksums, lineage, elapsed time, coordinates or rejection reasons |
| `jobs/*/attempt-*/` | External input, argument vector, logs, native optimizer files |
| `summary.json` | Completion state, accepted and failed attempts, distinct representatives and rescue-only counts |
| `STAGE.json` and `STAGE.sdf` | Lowest-energy representative and member list for each class within a model |

`--workers` controls independent external jobs. Each gets one numerical thread. `--timeout` is the maximum seconds per external attempt. `--retries` allows fresh attempts on process errors and timeouts. Completed rejects are retained on resume. A stage with no valid output stops the run, preserving earlier stages. Inspect the failure list even if a run completes. Times summed across attempts do not give parallel wall time. Use local Linux scratch for large campaigns when WSL mount I/O dominates.

Optimized structures are candidate minima. ORCA and optional xTB `--frequencies` filter nonpositive projected vibrational frequencies. MMFF and MACE return optimization endpoints. For chemistry outside this panel, inspect bonding, protonation, stereochemistry and low modes, and validate the ranking independently. Differences between stages include solvent models and optimizer effects. Neither populations nor explicit-solvent dynamics are inferred.

## Python API

```python
from PyConSolv.ensemble import Options, run

result = run("runs/my-first-search", Options(smiles="COCCO", attempts=50))
print(result["final_sdf"])
```

See [M3 transfer protocol](m3-transfer.md) for conditional benchmarks and [sampling research](sampling.md) for earlier controls.

## Experimental generation and promotion

Use one BLAS thread for small models. With xTB available, run

```bash
module load xtb
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m PyConSolv.ensemble --smiles OCCOCCO --policy flow --attempts 100 \
  --adaptive --refine gfn2 --limit 10 --frequencies --output runs/flow-example
```

The flow is a CPU NumPy multilayer network with two 64-wide tanh layers, sine and cosine inputs, time and a periodic velocity field. Each of 500 Adam steps fits shortest wrapped displacements between independent uniform torus samples and uniformly drawn unique archive members. Sampling uses 32 Heun steps. Each batch stores its training IDs, seed, 32 sampled vectors in radians and cost in records/model-*.json. Summaries give model batch time separately from MMFF work. Resume reuses the draws. Deleting a batch requires deterministic regeneration on the same platform. The model learns discovery history. It provides no Boltzmann weights.

After the first third of attempts and at least three distinct classes, 40% of non-embedding draws target generated angles, 40% use physical local kicks and 20% restart on a staggered grid. Ring embeddings remain separate. Compare --policy mixture for 30° isotropic wrapped kicks from uniform stored poses, shuffled to destroy cross-torsion training dependence, and harmonic for regularized local MMFF curvature at up to four sampled centers. Harmonic draws require a stable center. The untrained energy policy remains the default. All proposals still require relaxation and geometric validation.

Adaptive promotion replaces first-stage diversity picking with batches of four then three until the limit. The score starts at relative MMFF energy, adds a locally averaged, median-centered energy residual clipped at ±3 kcal/mol and shrunk with one zero pseudo-observation, and subtracts a diversity bonus up to 1.5 kcal/mol. Features are pair distances on the identity atoms. Kernel width is 0.45 Å RMS distance difference. Invalid outcomes consume budget. The second stage, if requested, keeps its original ranking. Use a finite limit smaller than the archive. Selecting all bypasses adaptation. Raw rescue and direct grid cannot be combined with --adaptive.

For experiments see the [generator comparison](m4-benchmark.md), [held-out results](m6-results.md) and [solvent, metals and reaction checks](refinement.md).

Two faster experimental policies learn marginal torsion distributions independently from the current archive. Both use a wrapped Gaussian of 30° standard deviation around each recorded angle and 5% uniform exploration per coordinate. The resample policy draws directly. The marginal policy uses the Fourier representation of the conditional flow matching velocity (12 harmonics, 24 Heun steps). Both discard joint correlations and can produce clashes. Test them with --policy marginal or --policy resample. See [the longer-chain study](m6-followup.md).
