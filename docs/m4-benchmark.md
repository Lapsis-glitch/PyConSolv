# Gas-phase generator pilot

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
