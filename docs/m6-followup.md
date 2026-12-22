# Exploratory follow-up on longer chains

The training-free energy policy remains the default. On six high-rotor systems (tools/m6_clock.py), 5 seeds per system, the neural flow failed to improve on independently shuffled torsion training. At 200 MMFF attempts, mean in-window counts were 50.87 energy, 54.20 flow, 55.93 shuffled, 44.33 Gaussian mixture and 40.57 regularized harmonic mixture. These counts use geometrically accepted MMFF endpoints. They do not require Hessians.

## Timing

Mean seconds for 200 attempts dropped from 3.69 to 1.79 for energy and from 4.67 to 2.60 for flow after conservative distance filtering. All 150 fixed-attempt counts and failure counts matched. Timed counts at two seconds rose from 32.63 to 49.47 and from 28.33 to 39.83 respectively. Hardware load varied. See [before](m6-clock.csv) and [after](m6-indexed.csv). The search used in-memory callbacks and includes proposal generation, model training, relaxation and online identity. It excludes disk checkpoints and offline scoring. The two-second curve is truncated at 200 attempts.

## Fresh test

Run `python tools/m6_clock.py docs/m6-fresh.csv --fresh` on six further molecules and five new seeds. Compare energy, ETKDG, neural flow, factorized flow and direct resampling. The latter two have the same target, a product of wrapped 30° Gaussian marginal kernels with 5% uniform exploration in each coordinate. A 12-term Fourier approximation and 24 Heun steps integrate the conditional velocity. Direct sampling is a check on whether solving the flow adds anything. Require a positive paired molecule bootstrap lower bound on the improvement at two seconds versus energy and ETKDG before recommending either method. Report fixed-200 outcomes too. Use the pooled minimum plus 3 kcal/mol on each molecule. This new experiment cannot change any held-out GFN2 decision.

## Results

Mean valid classes in the common window on the [fresh panel](m6-fresh.csv) were as follows.

| Policy | Two seconds | 200 attempts | Mean seconds for 200 |
|---|---:|---:|---:|
| Energy |55.47|60.53|1.90|
| Neural flow |44.03|61.27|2.69|
| Marginal flow |51.70|56.30|1.88|
| Direct resampling |51.90|55.53|1.89|
| Single-try ETKDG |34.20|37.30|1.95|

The marginal flow difference against energy at two seconds is −3.77 classes, paired molecule bootstrap interval −6.93 to −1.13. Direct resampling gives −3.57 [−5.50, −1.93]. Neural flow gives −11.43 [−17.70, −5.17]. The fast model does not pass. This comparison concerns MMFF discovery only.

**Embedding audit.** The internal ETKDG policy limits each embedding to a single iteration. It failed 79.23 of 200 attempts on average. In a separate [sensitivity run](m6-native.csv) using the RDKit default retry limit there were zero failures. Energy and ETKDG averaged 60.53 and 60.27 classes at 200 attempts, difference +0.27 [−15.30, +18.17]. At two seconds they averaged 57.2 and 40.8, difference +16.40 [+1.27, +31.03]. The result supports a speed advantage in this implementation. It does not show better classes per completed relaxation. Use `python tools/m6_clock.py docs/m6-native.csv --fresh --native` on Linux with fork workers. In both tests ETKDG goes through the common per-attempt validation pipeline. The M4 and held-out GFN2 panel use native multi-embedding instead.
