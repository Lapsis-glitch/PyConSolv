# M8 protocol: flexible molecules against complete CREST ensembles

Status on 2026-12-23, 11:28: all parts are fixed. Part 1 and the simulations of part 3 were fixed on 2026-12-22, 23:50, and part 2 now, before any search on a held-out molecule. No held-out structure has been displayed. One result has: on 2026-12-22 at 20:32 a progress check printed the log line of F7-6 with its number of CREST conformers (80). File names also show which runs have finished. Nothing in part 2 is based on this.

## Why a new comparison

- Earlier panels kept only the first ten CREST structures and gave every method ten GFN2 slots. Most molecules have more low-energy conformers than slots, so no method could reach a large lead.
- Earlier scores counted a conformer and its mirror image as two. CREST lists one of them. This changes the sign of the published M4 result. See the correction in [M4](m4-benchmark.md).

## Part 1: CREST baseline (fixed)

- Molecules: the 24 held-out molecules in [m8-panel.csv](m8-panel.csv), SHA-256 `63f2b7149f944f7d4e6521e3bd4f2d533bf5ceb6b1730d479d77181625a4698c`. `tools/m8_panel.py` states the selection rule. They have 7–12 torsions, eight molecules in each of three strata. The rule was written after CREST had reached 93–100% on development molecules with up to six torsions, so conclusions are limited to 7–12 torsions.
- Surface: GFN2-xTB with ALPB water.
- Program: CREST 3.0.2, `--imtdgc --gfn2 --alpb water -T 1`, all other settings at their defaults. One run per molecule, seed 59083 for the ETKDG and MMFF94 start geometry. The complete `crest_conformers.xyz` is kept.
- Cost: CREST's own count of energy and gradient calls, and CPU time.
- A run that crashes is repeated once from seed 59084. If that fails too, the molecule is left out of the main analysis and named in the report.
- Command: `python tools/m8_crest.py held-out 59083 water 12`

Amendment on 2026-12-22, 19:50, before any held-out run had finished:

- `crest_rotamers.xyz` is kept too, and every structure in it counts as found by CREST. CREST files a structure as a rotamer when its energy and rotational constants match an earlier one, so two different conformers that match by accident share one entry in `crest_conformers.xyz`. The first script threw that file away. All runs were stopped after 17 minutes and started again from the beginning.
- The second start used 14 workers instead of 12.
- F9-5 stopped in the first attempt because GFN2 moves a proton from oxygen to nitrogen in the starting structure and CREST refuses changed bonding. The repeat rule above applies to it.

Amendment on 2026-12-22, 22:20, before any PyConSolv run on a held-out molecule:

- The program is now **CREST 3.1.0** (official build `gnu-14-linux-x86_64` of commit 7ffa53c, SHA-256 of the executable `ba4881d41ffb96c1c3340dcbb64a513b6ca922656e7e437eca2771fd860efa87`), released the same day. All options stay the same. It replaces 3.0.2 because it is the stronger opponent: it samples the rotors of O–H, N–H and S–H groups by default, which 3.0.2 leaves out, and it keeps the conformers found before a restart.
- The runs with 3.0.2 were stopped after three of the 24 molecules. F7-6, F7-8 and F11-8 had finished and F9-5 had failed. Their ensembles were not opened. Apart from the number of conformers of F7-6 mentioned above, no result was seen.
- Command: `python tools/m8_crest.py held-out 59083 water 14`, with an unchanged copy of the scripts of that time.

Outcome on 2026-12-23, 07:30, before part 2 was fixed: CREST finished for 23 of the 24 molecules. It refused F9-5 from both seeds, again because the first optimization of the starting structure changed its bonds (exit code 156). By the rule above, this molecule is left out.

## Part 2: PyConSolv and the comparison (fixed on 2026-12-23, 11:28)

**Question.** Does PyConSolv find at least 10% more of the GFN2/ALPB minima within 3 kcal/mol than one default run of CREST 3.1.0, for less CPU time?

**Development.** The method was developed on 14 small molecules (up to six torsions), the six development molecules of the panel and three rings (12-crown-4, cyclodecanol and 11-undecanolide). All comparisons with CREST that had an influence on it used only these. Rules for single groups, such as rings, amides and anilines, were tested on several hundred other molecules. None of them is a held-out molecule. No search has been run on a held-out molecule.

**Scope.** Neutral, achiral, mostly acyclic organic molecules with 8–16 heavy atoms and 7–12 torsions, in implicit water. Development runs on molecules with up to six torsions ended in a tie, because both programs find nearly everything there.

### Search

- One run per held-out molecule: `python tools/m8_search.py held-out 59083 water 0.4 JOBS WORKERS`. This calls the public command with `--refine gfn2 --solvent water --explore N` and leaves every other option at its default. The numbers of jobs and workers do not change the result.
- N is 0.4 times the number of energy and gradient evaluations that CREST counted for the same molecule. A force-field clean-up counts as one evaluation. The starting Hessian from the force field, which takes about 0.4 of an evaluation, is not counted, but it is contained in the CPU time below.
- A search ends before N if its second half has found nothing new.
- The search does not see any CREST structure. The only number it takes from the CREST run is the count of evaluations.
- A run that fails is repeated once from seed 59084. If that fails too, the molecule gets a coverage ratio of 0.5.
- Results are not opened before all molecules are searched and scored.

**Programs.** xTB 6.7.1 and tblite 0.8.0 in the Python environment described below. `m8_search.py` and `m8_score.py verify` stop if they find another version of either. `m8_score.py verify` also stops if a search was made with other source files than those listed at the end of this part.

### Coverage

`python tools/m8_score.py verify` treats both programs alike:

1. The structures of both programs are optimized with xTB, GFN2, ALPB water, very tight. For CREST these are `crest_conformers.xyz` and the structures of `crest_rotamers.xyz` that match no listed conformer, up to 4 kcal/mol above its lowest valid one. On the development molecules this optimization lowered the energy by more than 1 kcal/mol in 3 of 4,156 cases. Structures with changed bonds or stereochemistry, and structures for which xTB failed twice, are dropped and counted.
2. The results are pooled and grouped into classes, starting from the lowest energy. Two structures are **the same conformer** if their energies differ by less than 0.5 kcal/mol and all of the following holds after superposition, for one way of matching equivalent atoms: the heavy atoms and the hydrogens on O, N and S agree within 0.25 Å (RMSD), no O–H, N–H or S–H bond differs by more than 40° in direction, and no pyramidal centre is inverted. A structure and its mirror image count as the same conformer. The directions of O–H, N–H and S–H bonds therefore distinguish conformers, and those of C–H bonds do not.
3. A program has found a class if any of its structures is the same conformer as the lowest structure of the class.
4. The energy window starts at the lowest class that is a true minimum. Classes within 3 kcal/mol of it are divided into those found by CREST only, by PyConSolv only and by both. In each group 40 random classes (or all, if fewer) get a Hessian. If it shows a saddle point, the structure is moved along the mode in both directions, and the class counts if one of the two optimizations ends in it. The size of the group is multiplied by the share of true minima. Hessians that fail twice are left out of this share.
5. Coverage is the corrected number of classes that a program found, divided by the corrected number in all three groups. It is an upper limit for the true coverage, because both programs can miss the same minimum.

### Primary endpoint

The coverage ratio of a molecule is the coverage of PyConSolv divided by that of CREST. It is limited to the range from 0.5 to 2, so that no single molecule can decide the result. The endpoint is the geometric mean over the molecules with its two-sided 95% confidence interval from Student's t distribution of the logarithms.

**The goal is met if the lower limit of this interval is at least 1.10 and the search needed less CPU time than CREST.** Any other result is reported as goal not met. That means that a lead of 10% was not shown, not that there is none. The limit is compared without rounding.

**CPU time.** The CPU ratio of a molecule is R × (evaluations of the search + N for each failed attempt) / (evaluations of CREST). The geometric mean over the molecules must be below 1. R is the CPU time per evaluation relative to CREST. `python tools/m8_cpu.py run 0.15 OUTPUT_DIR F7-0 F9-0 F11-1` measured it side by side with CREST: 1.58 for 5-hydroxypentanesulfonic acid, 1.58 for a chloroalkane with 9 torsions, 1.59 for dibutyl butylphosphonate. The code of this measurement lacked only the support for biaryls and the moves for large rings, which these molecules do not use. The largest value, rounded up to **1.60**, is used for all molecules.

Raw CPU times are listed, but they cannot decide this. The simulations of part 3 share the power budget of the laptop with the processor. A fixed GFN2 gradient took 37 ms while they ran and 10 ms after they were paused, and this happened during part of the CREST runs.

**Second test.** Only if the goal is met, the same lower limit is tested for the conformers that the search had found after 0.25 of the evaluations of CREST. A shorter search is identical to the start of a longer one, so this needs no extra run. The fixed order makes a correction for two tests unnecessary.

**Missing molecules.** Molecules for which CREST failed from both seeds are left out and named. A run stopped by the limit of 24 hours counts as failed. `m8_score.py table` refuses to work if data for any other molecule are missing.

### Secondary endpoints

These describe the result and carry no claim of their own.

- The coverage ratio without regard to the directions of O–H, N–H and S–H bonds, from all structures within 3 kcal/mol and without the Hessian correction. It is reported next to the main result.
- The ratio without molecules that contain an amide-type bond, also next to the main result. CREST does not turn such bonds, and PyConSolv does. Two of the 24 molecules have one.
- The ratio for each torsion stratum, its median, and the number of molecules above 1.10. The ratio without molecules for which CREST restarted.
- Differences in points. Windows of 1 and 2 kcal/mol. Coverage weighted by Boltzmann factor and degeneracy.
- Coverage against cost, from the evaluation at which each conformer was found.
- **Population in explicit water** (part 3).
- **Survival of force-field structures.** `tools/m8_survival.py` runs the route of commit 4639b44 (3,000 MMFF94 attempts, 300 representatives to GFN2) with and without its option `--merge-mirrors`. It compares the share of optimized structures that end as a new conformer within 3 kcal/mol, and the number of such conformers at equal cost.
- If time allows, a second seed for both programs, to show the scatter between runs. It does not change the main result.

### Known limitations

- One default run of CREST. Its other modes, more runs or a longer metadynamics would find more.
- The budget of the search is taken from the cost of CREST, which a user would not know. `docs/ensemble.md` gives a rule for choosing it.
- CREST collects conformers up to 6 kcal/mol, PyConSolv up to 3. Part of the cost of CREST goes into the range that is not scored.
- GFN2 with implicit solvent defines the minima. How well they describe a molecule in real solvent is the subject of part 3.

### Checksums and environment

First 16 digits of the SHA-256 sums:

```text
17fd555d04f9df93  src/PyConSolv/ensemble/__main__.py
d268208ada17fa53  src/PyConSolv/ensemble/adaptive.py
2ecfcab964d8952d  src/PyConSolv/ensemble/backends.py
ac703c13c0db7148  src/PyConSolv/ensemble/explore.py
d11248cadd22c9e1  src/PyConSolv/ensemble/flow.py
25b0c76952025ca5  src/PyConSolv/ensemble/identity.py
b426c42a0e306f56  src/PyConSolv/ensemble/optimizer.py
8a505e39cc8a25d4  src/PyConSolv/ensemble/pairs.py
7c9cd7e143f15f20  src/PyConSolv/ensemble/search.py
7181098ca3cb443e  src/PyConSolv/ensemble/surface.py
1c145f9f368183e8  src/PyConSolv/ensemble/workflow.py
0f0172a39ce5a7e1  src/PyConSolv/sampling/molecule.py
c0ca5ca0765e8607  src/PyConSolv/misc/torsions.py
75d19fd7c85ccacd  src/PyConSolv/refinement/explicit.py
b4de8685d1a2afa7  tools/m8_panel.py
d424a2b73a0936df  tools/m8_crest.py
04b785f8d56a087b  tools/m8_search.py
47fceecdf6a4bb7a  tools/m8_cpu.py
81b6a582c7097132  tools/m8_score.py
57bc5bd3800aefb4  tools/m8_explicit.py
5611db85c56b768e  tools/m8_survival.py
```

Python 3.10.13, NumPy 1.26.0, SciPy 1.15.1, RDKit 2024.9.1, tblite 0.8.0, xTB 6.7.1 (SHA-256 of the executable `debf27a9e0fa4bfb5ca75aafe4b90d8211f08ec2f4a482f375a4987212eaa12a`), each process with one numerical thread.

## Part 3: explicit water (simulations fixed on 2026-12-22, 23:50)

The simulations use neither ensemble, so they are fixed and started before part 2. The first 16 digits of the SHA-256 sums are `2fee1453efff1851` for `explicit.py`, `3dbdaa2bc03e267c` for `explicit_worker.py` and `a0b306822ad9a73a` for `gaff.py`. The script that compares them with the ensembles is fixed together with part 2.

Amendment on 2026-12-23, 10:30, before part 2 was fixed and before any of these simulations was analysed: the analysis in `explicit.py` now also distinguishes the two forms of partly conjugated rings, and it ignores the hydrogen atoms of NH₂ groups at flat atoms. The new sum is `75d19fd7c85ccacd`. The simulations do not depend on this. For all 24 molecules the torsions that define a conformer are the same as before.

- For each held-out molecule: `python tools/m8_explicit.py simulate water 4 OPENMM_PYTHON held-out`. GAFF2 with AM1-BCC charges, TIP3P, 298.15 K, 27 copies in three groups of nine levels, starting from random embedded structures. The simulation sees no structure from CREST or PyConSolv.
- The first 20% are discarded. The remaining frames of the normal copies are assigned to combinations of heavy-atom torsion wells, with symmetry and mirror images merged.
- A frame counts as covered if its combination occurs among the verified conformers of a program, taken from the same files as in part 2. This is evaluated twice: for conformers within 3 kcal/mol, and for each ensemble as delivered (CREST up to 4 kcal/mol after the cut in part 2, PyConSolv up to 3).
- Reported: covered population for both programs and for both together, the difference with its error from 15 blocks, the difference between the groups, and the mean difference over molecules with a bootstrap interval. No pass criterion.
- On triethylene glycol, the difference between the programs was 9.0 ± 0.4 points after 8 ns and 8.6 ± 0.5 points after 4 ns.
- A molecule that cannot be parametrized is left out and named.

## Note after the test (2026-12-23)

Everything above is unchanged since the runs. The code went on:

- **Explicit solvent.** `explicit.py` can now optimize frames of the simulation with the method of the search. The table planned in part 3 comes out the same with the new code, byte for byte. The comparison with optimized frames in the [results](m8-results.md#explicit-water) was not planned here. It was added after the planned results were known.
- **Search.** The code now also handles metal complexes, which none of these runs contain. F7-3 was repeated with the new code and gave the identical ensemble.
- **Source.** `tools/m8_score.py verify` only accepts searches made with the source code that it runs with. The tested version is archived in `runs/m8/source-2026-12-23.tgz`. Unpack it and set `PYTHONPATH` to its `src` and `tools` to repeat the scoring. Commit 1be4989 holds the same code, apart from `explicit.py`.
