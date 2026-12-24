# Gas-phase generator pilot

> **Correction, 2026-12-22. CREST is ahead of PyConSolv on this panel, not behind it.** The scores below count a conformer and its mirror image as two classes. All eight molecules are achiral, so the two always have the same energy and are the same conformer. CREST lists one of them and PyConSolv listed both, so CREST was credited with only about half of what it had found. With mirror images merged, the lead of 10.5 points becomes a deficit of 24.2 points:
>
> | Generator | Coverage as published | Mirror images merged |
> |---|---:|---:|
> | CREST standard | 50.94% | **88.6%** |
> | CREST quick | 50.05% | 83.8% |
> | PyConSolv energy | 61.45% | 64.4% |
> | ETKDGv3 + MMFF | 58.96% | 63.0% |
> | OpenConf ensemble | 29.00% | 35.2% |
>
> PyConSolv energy − standard CREST is −24.2 points (paired molecule bootstrap −36.7 to −11.7), and −15.1 (−33.3 to +1.5) with the DFT energies, where +16.8 was published. The ten-structure cap also hides most of what CREST finds. `python tools/m8_mirrors.py` repeats this from the recorded data ([per-run values](m8-mirrors.csv)). Since this correction, the search merges mirror images by default. The [M8 protocol](m8-protocol.md) compares complete ensembles. The text below is unchanged.

[Per-run CSV](m4-results.csv) covers eight small organics and three starting seeds per arm. Each arm supplied up to ten structures in returned order to the same GFN2-xTB very tight optimization and Hessian. We reject changed connectivity, detected stereo changes and nonpositive vibrational modes. We pool surviving structures per molecule and greedily group in energy order with graph symmetry, proper rotations, 0.25 Å RMSD and polar-H direction checks. Coverage is the mean fraction of those observed classes within 3 kcal/mol of the best observed electronic energy. The energy safeguard counts runs within 0.5 kcal/mol. This is a retrospective, incomplete denominator on a surface also used by CREST.

| Generator | Coverage | Mean hits at 5 / 10 | Within 0.5 | Failed / tried | Median generation / total s |
|---|---:|---:|---:|---:|---:|
| PyConSolv energy |61.45%|4.54 / 7.79|23/24|0/235|0.59 / 6.38|
| ETKDGv3 + MMFF |58.96%|4.25 / 7.17|23/24|0/237|0.40 / 6.21|
| CREST standard |50.94%|4.63 / 7.58|24/24|17/222|248.43 / 253.61|
| CREST quick |50.05%|4.25 / 7.71|23/24|2/226|74.25 / 77.63|
| OpenConf ensemble |29.00%|2.79 / 4.08|15/24|0/180|0.30 / 4.94|

The paired molecule bootstrap interval for the 10.51 percentage point difference versus standard CREST spans −4.49 to +25.29 points. The difference versus ETKDG is 2.49 points with a descriptive interval of +0.35 to +5.36. Much of the CREST comparison depends on easy cases. Standard CREST covers 35.7% vs PyConSolv's 19.0% on butanediol and 38.5% vs 15.4% on aminopropanol. All 19 failed slots had nonpositive frequencies. No retries were allowed. No general accuracy claim follows. Longer CREST lists may have useful entries beyond the cap. The default organic method used here has no learned component.

## Reproduction

Use one thread per process, RDKit 2025.03, OpenConf 0.0.21, CREST 3.0.2 at runs/m4/crest/crest and a working xTB 6.7.1 on PATH. The CREST binary SHA256 was 201db7940796c4af3652245ba7c8e1a4234767f4e19223772fbd83098d5f2142. The module xTB SHA256 was debf27a9e0fa4bfb5ca75aafe4b90d8211f08ec2f4a482f375a4987212eaa12a. The default executable on this host corrupted XYZ element labels. All downstream scores were recomputed from saved generator coordinates using the working module. Total time adds the original generation time to the replayed scoring time. Concurrent load and cold imports make timings indicative. No matching of native computational budgets is implied.

Run from a clean checkout with the dependencies installed. Keep raw runs separate when changing software.

```bash
module load xtb
export PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tools/m4_compare.py standard crest pyconsolv rdkit openconf
python tools/m4_score.py
python tools/panel_intervals.py docs/m4-results.csv pyconsolv standard crest rdkit openconf
```

PyConSolv and RDKit use 100 attempts, OpenConf uses the ensemble preset, and CREST uses GFN2 with either --imtdgc or --quick. CREST starts from a seeded RDKit/MMFF pose. Its internal randomness is uncontrolled. The CSV lists actual caps, attempts, failures, class counts, energy gaps in kcal/mol and wall seconds.

## Exploratory change of scoring surface

After the initial comparison we calculated ORCA 6.0.0 r²SCAN-3c TightSCF gas-phase single points on **all 200** pooled GFN2 class representatives, including those outside the GFN2 window. We assigned each member its existing representative's energy and recomputed each molecule's 3 kcal/mol window from the DFT minimum. The ten-slot choices and geometric assignments stayed fixed. Run `module load orca` then `python tools/m4_dft.py` to regenerate the [DFT score table](m4-dft.csv).

| Generator | DFT single-point coverage | Within 0.5 kcal/mol |
|---|---:|---:|
| ETKDGv3 + MMFF |70.95%|24/24|
| PyConSolv energy |67.27%|23/24|
| Standard CREST |50.50%|24/24|
| Quick CREST |48.61%|23/24|
| OpenConf ensemble |37.33%|18/24|

PyConSolv's gap versus ETKDG changed sign from +2.49 to −3.68 percentage points (paired molecule interval −12.31 to +1.08). Against standard CREST it was +16.77 [−1.19, +32.94]. The ranking is sensitive to the scoring Hamiltonian. This check is conditional on GFN2 geometries and successful frequency validation. It cannot recover classes removed in that step, confirm DFT minima, establish equilibrium populations or support a general accuracy claim.
