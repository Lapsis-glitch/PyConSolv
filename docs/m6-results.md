# Held-out result and decision

> **Correction, 2026-12-22.** The scores below count a conformer and its mirror image as two classes, although all six molecules are achiral. This hid most of the lead of CREST, which lists only one of the two. With mirror images merged, mean coverage is 54.0% for standard CREST (published 32.3%), 36.6% for energy + adaptive (26.4%), 35.2% for flow + adaptive (25.9%), 29.3% for energy (24.2%), 28.2% for flow (23.2%), 29.5% for shuffled (21.9%) and 26.4% for ETKDG (20.8%). Combined − CREST is −18.7 points (−29.0 to −8.3) instead of −6.4. The decision stands: flow − energy is −1.1 (−4.2 to +3.0) and flow − shuffled −1.3 (−6.0 to +3.6). `python tools/m8_mirrors.py` repeats this from the recorded data ([per-run values](m8-mirrors.csv)). The text below is unchanged.

**Keep the training-free default.** Neither flow matching nor the combined method met the [frozen criteria](m6-plan.md). The [108 runs](m6-results.csv) cover six new molecules with two starting seeds, nine arms and ten GFN2 slots per run. All 12 standard CREST searches used for scoring terminated normally. Timing includes downstream refinement. CREST performed much more search work on the target Hamiltonian.

| Arm | Mean coverage | Mean hits at 5 / 10 | Within 0.5 kcal/mol | Rejected / 120 | Median seconds |
|---|---:|---:|---:|---:|---:|
| Standard CREST |32.32%|4.67 / 8.58|12/12|4|1093.09|
| Energy + adaptive |26.40%|3.25 / 6.67|8/12|1|17.75|
| Flow + adaptive |25.89%|3.17 / 6.58|7/12|2|16.68|
| Energy |24.20%|3.75 / 6.50|7/12|1|16.72|
| Gaussian mixture |24.11%|3.33 / 6.50|8/12|1|16.98|
| Flow |23.16%|3.25 / 6.33|5/12|1|17.83|
| Shuffled |21.95%|3.17 / 6.08|6/12|1|16.59|
| ETKDGv3 + MMFF |20.82%|3.00 / 6.08|5/12|1|14.85|
| OpenConf ensemble |10.23%|1.75 / 3.83|0/12|5|15.45|

The observed GFN2 union within 3 kcal/mol contained 27 ester, 50 diamine, 12 sulfone, 28 ether, 22 phenoxy and 44 nitrile classes. All rejected slots had nonpositive vibrational frequencies. The 0.5 kcal/mol threshold uses the best observed electronic energy. OpenConf replay reproduced the exact ten input geometries in ascending returned energy order for every run. Results apply only to this preset and cap.

## Paired differences

Average over seeds first. Intervals are descriptive 95% percentiles over 50,000 molecule bootstrap resamples, in percentage points. Six molecules offer limited precision.

| Difference | Estimate | Interval |
|---|---:|---:|
| Flow − energy |−1.04|−2.79 to +0.77|
| Flow − mixture |−0.95|−2.62 to +0.76|
| Flow − shuffled |+1.21|−0.71 to +3.76|
| Adaptive − energy |+2.20|−1.42 to +5.60|
| Combined − flow |+2.73|−1.52 to +7.39|
| Combined − CREST |−6.43|−10.86 to −2.47|
| Combined − ETKDG |+5.07|−2.63 to +13.22|
| Combined − OpenConf |+15.66|+3.75 to +30.54|

Flow supplied 25.4 proposals per 100 attempts on average. It contributed 8.2 MMFF classes per run that were found only by these draws, compared with 10.9 for shuffled and 5.8 for the mixture. The data provide no convincing advantage for learned cross-torsion relationships. The [separate timed study](m6-followup.md) also favors the training-free default.

As an exploratory ceiling check we promoted the full energy-policy archive at seed 59083 for the ester and ether. Of 73 and 83 classes, 9 and 1 failed. Respectively 30 and 16 distinct GFN2 classes fell within 3 kcal/mol of the best in each archive. The ten static choices recovered 8 and 7, adaptive 7 and 6. This is a separate denominator. Better transfer between energy surfaces remains an important opportunity.

## Reproduction and deviations

Use the [M4 environment](m4-benchmark.md), with the CREST executable also at runs/m6/crest/crest. Use fresh run directories. The frozen protocol and initial code are in c719619. The SMARTS exclusion of cumulated double bonds initially rejected the sulfone. We narrowed that check to a central carbon and retained the entire panel. Two original ether jobs produced no final records in a batch that reported the earlier sulfone exception. We preserved completed jobs and reran only the missing ether records with a higher subprocess timeout. These are fresh CREST searches from the same seeded MMFF starts. Internal CREST randomness is uncontrolled. Timing covers successful runs only and excludes interrupted work.

The original 100-attempt runs predate the distance filter optimization. Reproduction on newer revisions may be faster. The scoring code still applies the full identity rule. The cap matches the number of downstream jobs. Wall time varied with simultaneous CPU load, and the methods did not receive identical search time. No inference about unobserved classes, other molecules, DFT minima or solution populations is justified.

```bash
module load xtb
export PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CREST_TIMEOUT=10800 python tools/m6_panel.py standard
python tools/m6_panel.py energy adaptive flow mixture shuffled combined rdkit openconf
python tools/m6_panel.py score
python tools/panel_intervals.py docs/m6-results.csv flow energy mixture shuffled
python tools/panel_intervals.py docs/m6-results.csv combined standard rdkit openconf
python tools/m6_ceiling.py
```
