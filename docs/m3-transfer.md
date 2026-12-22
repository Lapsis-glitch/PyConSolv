# Reproducing the M3 conformer transfer pilot

The project moved the MD swarm proposal to a later stage. This exploratory pilot measures loss of minima during pre-relaxation and ranking. It uses four unbranched neutral C/H/O chains only. The torsion path, equivalences, graph test, and hydrogen-bond flag assume these molecules. Do not extrapolate them to stereogenic, cyclic, charged or metal-containing systems.

## Inputs and software

Use a fresh scratch checkout for new production data. The runner skips existing result files and the panel generator refuses an existing panel. The recorded hashes in runs/m3/inputs.sha256 identify the original inputs and executables. Preserve the protocol, raw logs and results separately. The original workspace uses Ubuntu WSL, RDKit in the PyConSolv conda environment, ORCA 6.0.0, xTB 6.7.1, and a separate conda environment called mace with the cached MACE-OFF23 small weights. g-xTB used the [v2.0.1 Linux binary](https://github.com/grimme-lab/g-xtb/releases/tag/v2.0.1) extracted under runs/m3/gx with one leading directory removed. Its archive SHA-256 is cdfb81164f8d3300fc451dbbf2414528b533e71f7a30ec824b564cd30d6d9e5c. Keep this executable separate from the GFN2 version. Use licensed ORCA binaries. No training or GPU is necessary.

From the checkout root in the PyConSolv environment, load the installed modules. Adjust worker counts to memory and CPU resources. Worker count and execution order affect timing comparisons. The original run also assigned the final 32 DFT jobs to spare workers after xTB finished. A single queue suffices for reproduction.

```bash
module load orca/6.0.0 xtb/6.7.1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
mkdir -p runs/m3
python tools/m3_panel.py
python tools/m3_methods.py 12 vac water chloroform gx
~/miniconda3/envs/mace/bin/python tools/m3_methods.py 3 mace
python tools/m3_methods.py 12 dft
python tools/m3_analyze.py
python tools/m3_confirm.py
python tools/m3_cost.py
python tools/m3_rescue.py
python tools/m3_solvation.py 5
python tools/m3_sensitivity.py
python tools/m3_report.py
python -m pytest -q tests/test_m3.py
```

## Interpretation

- **Primary paired experiment.** Every raw proposal and corresponding MMFF-relaxed proposal is independently optimized at GFN2-xTB in each environment. Use the union within each molecule and environment. The raw grid and shifted grid have equal size. The random sample adds 64 starts per molecule. Frequency checks are part of the measured costs. Optimizations with a different covalent graph, failure, or a nonpositive projected vibrational frequency are ineligible. No automatic saddle repair. A class found by one route alone is retested by perturbing one paired proposal. An individual perturbation tests local repeatability, not discovery probability. Keep the 10% prespecified perturbations distinct from extra checks after identifying exclusive hits.
- **Ranking experiment.** At each proxy level independently optimize one representative per MMFF class. Rank the original source IDs by relaxed proxy energy. Promote the same original MMFF geometries to ORCA irrespective of method. This measures a selector with common ancestry, not a fully sequential relaxation cascade. The target set is conditional on the MMFF sources. The primary r²SCAN-3c calculations use gas-phase electronic energies, TightSCF, TightOpt and Freq. MACE uses ASE BFGS with maximum force 0.003 eV/Å. MACE endpoints have no Hessian checks.
- **Budget replay.** Costs are measured process CPU seconds, including child processes. Each path is randomly reordered 500 times on the same recorded proposals, so these are conditional averages. The paired comparison charges each proposal independently. The separate cost.csv simulation pre-relaxes and clusters the whole MMFF pool once, charges the measured classification time and promotes one lowest-energy member per source class. Its direct comparator starts from the unoptimized geometries in random order. The hybrid then spends any remaining budget on direct proposals. Both assume the common initial coordinates already exist. These do not measure optimal direct selection or elapsed throughput. Cost includes Hessians for xTB. Times exclude initial model loading, panel generation and some file handling.
- **Exploratory follow-ups.** Solvent sensitivity at DFT is vertical CPCM at fixed gas geometries. GFN2 ALPB includes geometry changes. The secondary DFT probes use the same raw attempts and the matching directly relaxed GFN2 geometries of each vacuum-only route discrepancy. Compare them to the frozen MMFF-derived target set without adding them to the ranking denominator. For the balanced analysis select one random source per observed DFT class over 2,000 replicates and permute the ranks. This uses oracle knowledge to diagnose multiplicity and cannot be deployed as a selector. The OH contact flag requires H···O ≤ 2.5 Å and O–H···O ≥ 120°. The geometry agreement test allows reflection and chemical chain reversal and excludes methyl-H rotations.

## Output map

All pilot artefacts are under runs/m3. The panel and JSON records retain coordinates in Å. Absolute electronic energies in records use kcal/mol for within-method differences only. Individual calculations are keyed by molecule, source index, path and method. The paired, matched, paths, unique, noise and confirmation tables describe GFN2 coverage. The rank, windows, coverage, timings and sources tables cover source promotion. The vertical and solvent tables cover fixed-geometry CPCM. The rescue, agreement and balanced tables cover follow-ups. The CPU tables must be read with their associated protocol. Neither energy-window membership nor optimization frequency is a Boltzmann population.

## Supplemental checks

Run tools/m3_egcheck.py for tighter EG calculations, tools/m3_saddle.py for the displaced BD control, and tools/m3_direct_cost.py for the measured optimization-only replay. The latter uses the observed identities and median incremental validation costs after deduplication. Use the same environment variables and modules as above.

The exploratory water study requires runs/m3/water_dft/plan.md. Use tools/m3_water.py freeze once in a new run, then tools/m3_water.py run 24 and tools/m3_water_check.py. The experiment deliberately omits arm labels during geometric clustering. To audit completed jobs, use tools/m3_water.py audit with its original lock. The package validation panel runs separately via tools/validate_ensemble.py 5 and tools/audit_ensemble.py. The integer arguments set worker counts. No external scheduler is used.

For the three excluded water jobs, tools/m3_water_repair.py continues the nonconverged case from its last printed coordinates and tests displacements of ±0.2 Å maximum atomic motion along each imaginary mode. These runs are supplemental only. The packaged direct grid is checked by tools/m3_grid_check.py against the nominated GFN2 water endpoints. Then tools/m3_grid_dft.py uses the first matching grid endpoint for each paired DFT addition. This is retrospective selection using reference information. The code therefore tests reachability and cannot establish automatic discovery at a fixed DFT budget.

The 96-run engineering panel preceded the addition of the grid switch. Its original wheel is saved separately under runs/ensemble-validation/wheel. The panel plan contains source checksums. Reproduction with changed code must use a fresh output directory and is a new validation. The final wheel and the final example live under runs/m3/dist and runs/m3/final-wheel-example, respectively. Their package version intentionally matches the development base. Use the SHA-256 digest and manifest to identify builds.
