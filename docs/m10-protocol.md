# M10 protocol: a second comparison with CREST for metal complexes

*Written on 26 and 27 December 2026, before the complexes were drawn.*

**Question.** Does PyConSolv find at least 10% more of the GFN2/ALPB minima of a flexible transition-metal complex within 3 kcal/mol than one default run of CREST, with at most 40% of its energy and gradient evaluations?

**Why a second comparison.** The [first one](m9-results.md) missed its goal. PyConSolv found 1.02 times as many conformers as CREST (95% interval 0.66 to 1.57). The search was changed afterwards, and the same eight complexes showed what to change. On these, the improved version reaches 1.28 [0.97, 1.70], which proves nothing. Only new complexes can show whether it is better. The first result stays valid for the version and the complexes that it tested. Both are reported together, whatever this comparison shows.

This page describes what differs from the [protocol of M9](m9-protocol.md). Everything else is the same: the options of CREST, the command and the budget of the search, the definitions of a conformer and of another compound, the scoring and the endpoint.

## Complexes

- **Source.** The third file of [tmQM](https://github.com/uiocompcat/tmQM), as in M9. Apart from the nine complexes that M9 drew, nothing in it has been looked at. It was read only to make sure that it does not contain four complexes that a review had used.
- **Rule.** `python tools/m10_panel.py 3 16 6 runs/m10/held-out` goes through the file in a new random order (seed 20261226). It takes complexes that the search accepts, with 30–70 atoms, with 7–12 rotatable bonds, and that keep their bonds and the arrangement of their donors in an optimization with GFN2 in dichloromethane. At most three of them have the same metal. The nine complexes of M9 are left out.
- **Panel and reserves.** The first 16 complexes are the panel. The next six are reserves. If CREST fails twice for a complex, the next reserve takes its place, and the complex is named. If no reserve is left, the comparison goes on with fewer complexes.
- **Why 7–12 rotatable bonds.** The comparison for organic molecules ([M8](m8-protocol.md)) used the same range, because both programs find nearly everything below it. M9 took complexes with 5–10 rotatable bonds and ring coordinates together. None of its eight complexes has more than eight rotatable bonds, and CREST found at least 95% of the conformers of five of them. No program can be 10% better there. Ring coordinates do not count here, because they say little about how difficult a complex is. Three complexes of the dry run have 8 to 10 of them and at most one rotatable bond. They have 2, 16 and 24 conformers within 3 kcal/mol. CREST found all conformers of two of them and 19% for the third one. The result of this comparison only holds for complexes with 7–12 rotatable bonds.
- **Why up to three with the same metal.** The complexes of this file that fit have only nine different metals, as M9 has shown.
- **Starting geometry.** Both programs start from the geometry after the optimization with GFN2 in dichloromethane. M9 used the geometry in tmQM. CREST refuses an input if its own first optimization changes a contact, for example between the metal and the carbon atom of a chelating carboxylate. This happened with one of the nine complexes of M9 and with one of four in the dry run below. In this case, CREST recommends to optimize the structure before.

## Programs

- **CREST.** CREST 3.1.0 with a [fix for a memory error](#a-memory-error-in-crest-310) and the same options as in M9 (`--imtdgc --gfn2 --alpb ch2cl2 -T 4`, `--chrg` for ions). One run per complex, repeated once if it fails.
- **Search.** The code of commit `fcade64`. This page and its scripts were added afterwards and do not change the search. One run per complex with the public command, seed 59083, all other options at their defaults, and 0.4 times the evaluations that CREST counted. If it fails twice, the complex gets a ratio of 0.5. Conformers that it finds beyond this budget do not count.
- **Judge.** The same functions of this version decide for both programs what a conformer is and what another compound. Since M9, they have become more tolerant towards distorted structures ([problems found](m9-results.md#problems-found-on-the-way)).
- **Commands.** The scripts of M9 are used without any change. With `M9_ROOT=runs/m10`, the path of the fixed CREST in `M8_CREST` and one thread for OpenMP and BLAS, `python tools/m10_run.py runs/m10/held-out 16 7 4` runs the whole comparison. It starts `m9_compare.py crest runs/m10/held-out 1 4 NAME` and `search runs/m10/held-out 0.4 1 4 NAME` for one complex after the other, up to seven at a time and the largest first. When all are finished, it scores them with `verify` and `table` and writes the additional tables described below.

## A memory error in CREST 3.1.0

In the trial below, the published program of CREST 3.1.0 crashed for four of eleven complexes. They crashed in all eleven attempts that were not stopped before, always at the same step and with the message "double free or corruption".

- **Cause.** Before CREST turns X–H groups, it looks for rings with a search for the shortest path in the graph of the bonds (`src/graphs/dijkstra.f90`). If the graph has separate parts, this search reads and writes outside its memory. In all four complexes, CREST does not see the bonds between the metal and two ligands, for example two water molecules, so the graph has three parts. In the other seven complexes, it is in one piece. The call stacks of the crashes and a build with AddressSanitizer show this error. It was reported to CREST on 26 December 2026 with a fix of three lines ([pull request 508](https://github.com/crest-lab/crest/pull/508)), which is not part of a release yet. The fix ends the search when no atom is left that can be reached. It does not touch the sampling, the energies or the sorting.
- **Consequence.** Three of the four complexes have zinc. With the published program, about a third of the complexes would be lost, and not at random. CREST, therefore, gets the fix for all complexes.
- **Build.** Tag `v3.1.0` (commit 7ffa53c) with the change of the pull request (commit 4d6800e), the CMake options of the release and the same OpenBLAS, but GCC 13.3 instead of 14.3. The commands are at the end of this page.
- **Same results as the published program.** Both optimized the same 120 structures of three complexes. All energies and geometries are identical in all printed digits, and so are the numbers of evaluations. The fixed program needs 2–3% more CPU time. It passes the 42 tests of CREST. Both also ran the whole search for LUPTEV with one thread and the same random numbers, which a debugger set, because CREST has no option for this. The output is identical, with all energies and numbers of structures, until the published program crashes after 55 minutes. The fixed one goes on and ends normally.
- **The complexes that crashed.** IJEDUX ends normally with the fix. LUPTEV failed twice more, but for another reason. This complex falls apart easily in the metadynamics, and both times CREST was left without any structure that has the bonds of the input. It then stops with a runtime error ("Attempt to DEALLOCATE unallocated 'topo'" and "End of file"). The published program stops at the same lines of the source if it gets such structures. This is an ordinary failure of CREST, for which the rule with the reserves was made. With four threads, LUPTEV has not finished with either program. The runs of GEKGOU and IWEWAJ had not ended when this page was written.
- **A whole run.** UVOXEJ, which the published program had finished, ran through the whole comparison again with the fixed one. CREST used 291,190 instead of 287,000 evaluations and found 94% instead of 81% of the conformers, so the ratio is 1.07 instead of 1.23. CREST uses new random numbers in every run. Two runs, therefore, differ with the same program as well.
- **M9 is not affected.** AddressSanitizer finds no error for the start structure and the lowest conformer of the eight complexes of M9. The same holds for the complexes of the trial that the published program finished.

## Trial with development complexes

All complexes in this section come from the first file of tmQM, which was used to develop the search.

- **Dry run.** Four complexes from an earlier version of the rule tested the whole procedure. The rule and the starting geometry changed after it, as described above.
- **Trial panel.** `m10_panel.py` then drew 15 complexes from the first file with the final rule. The trial used the eleven that have one of the nine metals of the third file. One of them, UVOXEJ, was already part of the dry run. Before the first result of the other ten was read, it was fixed in writing what the trial may change: errors in the scripts, the number of parallel jobs, and the search in one round at most and only for a cause that can be named. It may not change the rule for the complexes, the budget, the endpoints or the goal.
- **What it changed.** CREST got the fix described above, and crashed runs are now ended. The code of the search did not change.

| Complex | Metal | Atoms | Rotatable bonds | Conformers | CREST | PyConSolv | Ratio | Evaluations |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GEMCIM | Cd | 69 | 12 | 3848 | 52% | 94% | 1.81 | 40% |
| ANOBUD | Ni | 57 | 9 | 89 | 60% | 100% | 1.68 | 40% |
| ROYKOI | Ag | 54 | 9 | 34 | 44% | 94% | 2.00 | 22% |
| IJEDUX | Zn | 47 | 7 | 30 | 40% | 100% | 2.00 | 40% |
| UVOXEJ | Pd | 49 | 8 | 16 | 81% | 100% | 1.23 | 7% |
| LULKAH | Ni | 70 | 8 | 5 | 100% | 100% | 1.00 | 5% |

*Conformers within 3 kcal/mol that at least one of the two programs found, and evaluations of PyConSolv as a share of those of CREST. Ratios above 2 count as 2. CREST was the fixed program for IJEDUX and the published one for the others.*

Over these six complexes, PyConSolv finds 1.57 times as many conformers as CREST (95% interval 1.16 to 2.11, standard deviation of the logarithms 0.28). Without conformers that have a new bond to the metal, the ratios of ANOBUD and ROYKOI are 1.66 and 1.60, those of GEMCIM, IJEDUX and UVOXEJ do not change, and LULKAH has no conformer left. LUPTEV has no ratio, because CREST failed. GEKGOU, IWEWAJ, ZICTEO and OKOJOQ were not finished when this page was written, and their results will be on the results page. None of this counts for the goal, because the search was developed with complexes of the same file.

## Rules for incidents

- A CREST run is ended if its log reports a fatal signal and it is still there a minute later, or if it uses no CPU time for 15 minutes. In the trial, crashed runs hung instead of ending. `m10_run.py` does this, and such a run counts as failed. The evaluations of a failed run do not count for the budget of the search.
- A run that is cut off from outside starts again from the beginning with the same settings. This can be a crash of the computer, or a guard that ends all jobs before the disk or the memory is full. It does not count as a failure. If the selection of the complexes is cut off, it is repeated in a new folder. It gives the same complexes, because the order is fixed.
- The guard can also pause all jobs. CREST and the search have no time limit, so a pause does not change their results. In the scoring, an optimization ends after one hour and is tried twice. If optimizations fail there and a pause lies in this time, the scoring of this complex is repeated in a new folder.
- The code does not change from the draw until all complexes are scored. If an error makes a change necessary, the results before and after it are reported separately.
- Nothing is opened before all complexes are scored. Until then, only the numbers of finished and failed runs are read, and the disk space and memory that they use.

## Endpoint

**Primary endpoint.** As in M9, the coverage ratio of a complex is the coverage of PyConSolv divided by that of CREST, limited to the range from 0.5 to 2. The endpoint is the geometric mean over the complexes with its two-sided 95% confidence interval from Student's t distribution of the logarithms. **The goal is met if the lower limit is at least 1.10.** Any other result is reported as goal not met.

**What this takes.** On the complexes of M9, the logarithms of the ratios of the improved version have a standard deviation of 0.34. With the same scatter and 16 complexes, the mean ratio has to be about 1.32. The goal can, therefore, be missed although PyConSolv is better on average.

**Two tests of one question.** If the true ratio were exactly 1.10, each of the two comparisons would meet the goal by chance with a probability of 2.5%, and at least one of them with 5%. This has to be kept in mind if the second one succeeds.

**Second test and secondary endpoints.** As in M9: the same limit after 0.25 of the evaluations of CREST, only if the goal is met, and without a claim of their own the ratio with the other compounds that CREST finds, the windows of 1 and 2 kcal/mol, the coverage weighted by Boltzmann factor and degeneracy, and the differences in points. CPU time is reported but does not decide anything.

**New secondary endpoints.** Two more ratios are reported, without a claim of their own.

- **Without new bonds to the metal.** This ratio leaves out conformers in which a free donor atom or a C–H bond has bound to the metal (`tools/m10_bonds.py`). The search keeps them, and the scoring counts them. CREST compares the bonds of its structures with those of its input and can remove such conformers, so counting them could favour PyConSolv. On the complexes of M9, however, CREST had listed 58 of the 104 known ones. They are left out for both programs, and the window still starts at the lowest conformer of all. On the complexes of M9, this changes the ratio of the improved search from 1.32 to 1.29, if only CREST and this version are compared.
- **Without the complexes that need the fix of CREST.** If PyConSolv were better only for these complexes, the result would rest on our own build of CREST. `tools/m10_exposure.py` finds them after the scoring. It runs the step with the memory error for the start structure and for the lowest conformer of CREST, with the source of the published program and AddressSanitizer. A complex is left out unless both runs end normally. In the trial, this leaves out IJEDUX and changes the ratio from 1.57 [1.16, 2.11] to 1.49 [1.04, 2.14].

## Known limitations

- CREST is not the published program, but a build of our own with the fix above.
- Complexes for which CREST fails twice are replaced. The result, therefore, does not hold for complexes that fall apart easily, such as LUPTEV in the trial.
- Sixteen complexes and one run of each program.
- 30 to 70 atoms and 7 to 12 rotatable bonds. The result says nothing about complexes with rigid ligands.
- Only nickel, palladium, platinum, copper, silver, gold, zinc, cadmium and mercury. The third file has no complexes of other metals that fit. M9 has the same limitation.
- Only closed-shell complexes without ligands that are bound through neighbouring atoms, such as alkenes and cyclopentadienyl.
- The comparison says how completely the programs find the minima of GFN2, and not how good these minima are.

## Checksums and environment

First 16 digits of the SHA-256 sums:

```text
7bea53296c6ee627  src/PyConSolv/ensemble/__init__.py
933a8f8d969f6388  src/PyConSolv/ensemble/__main__.py
d268208ada17fa53  src/PyConSolv/ensemble/adaptive.py
73861f9f504016a4  src/PyConSolv/ensemble/backends.py
4436a57fa7ab92ec  src/PyConSolv/ensemble/complexes.py
b87b7f729bb2f192  src/PyConSolv/ensemble/explore.py
d11248cadd22c9e1  src/PyConSolv/ensemble/flow.py
7e6628e57373947e  src/PyConSolv/ensemble/identity.py
88a5b96722812c45  src/PyConSolv/ensemble/mace_worker.py
b196d67b076ceedc  src/PyConSolv/ensemble/optimizer.py
8a505e39cc8a25d4  src/PyConSolv/ensemble/pairs.py
46f040eef99e5bc1  src/PyConSolv/ensemble/search.py
32041838a609c59e  src/PyConSolv/ensemble/surface.py
1120673f96aaaf0c  src/PyConSolv/ensemble/workflow.py
1fe38919e3385dd5  src/PyConSolv/sampling/molecule.py
c0ca5ca0765e8607  src/PyConSolv/misc/torsions.py
3b562355d947aa2b  tools/m10_panel.py
81b0e1bbe9e97689  tools/m10_run.py
b847add382c8b801  tools/m10_bonds.py
3eee70231d797467  tools/m10_exposure.py
485e8b795061567f  tools/m9_panel.py
e0fa4ddebafc3e80  tools/m9_compare.py
81b6a582c7097132  tools/m8_score.py
d424a2b73a0936df  tools/m8_crest.py
04b785f8d56a087b  tools/m8_search.py
```

The scripts `m9_panel.py`, `m9_compare.py`, `m8_score.py`, `m8_crest.py` and `m8_search.py` are the same as in M9.

Python 3.10.13, NumPy 1.26.0, SciPy 1.15.1, RDKit 2024.9.1, tblite 0.8.0, xTB 6.7.1 (SHA-256 of the executable `debf27a9e0fa4bfb5ca75aafe4b90d8211f08ec2f4a482f375a4987212eaa12a`) and the CREST of the following commands (`81a98b8a488265d465710e97ff73a05ada7cb4159863adbcf49f7e1e2ef6804b`). The published CREST 3.1.0, which M8 and M9 used, has `ba4881d41ffb96c1c3340dcbb64a513b6ca922656e7e437eca2771fd860efa87`.

```bash
git clone --branch v3.1.0 --recurse-submodules --shallow-submodules https://github.com/crest-lab/crest.git
cd crest
curl -L https://github.com/crest-lab/crest/pull/508.diff | git apply
FC=gfortran-13 CC=gcc-13 CXX=g++-13 cmake -B _build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DSTATICBUILD=ON -DWITH_TESTS=ON -DBLA_VENDOR=OpenBLAS
ninja -C _build
ctest --test-dir _build
```

The program for `m10_exposure.py` (`cbbf3f849fa1dce5f3853b187293bc665abb882b3c7c25a0dd3387cfcce295e5`) comes from the same tag without the change of the pull request:

```bash
FLAGS="-g -O1 -fno-omit-frame-pointer -fsanitize=address"
FC=gfortran-13 CC=gcc-13 CXX=g++-13 cmake -B _asan -G Ninja -DCMAKE_BUILD_TYPE=None -DWITH_TESTS=OFF \
    -DCMAKE_Fortran_FLAGS="$FLAGS -fbacktrace" -DCMAKE_C_FLAGS="$FLAGS -fbacktrace" -DCMAKE_CXX_FLAGS="$FLAGS"
ninja -C _asan
```

The checksum of another build differs, because CREST stores the time and the name of the computer. The change that was used has the SHA-256 `2d036649d49d499a3a9be46a2b7b918901ec09e18c8e9670bc713bf03a16e8cb`.

## First amendment: conformers that CREST removes because of their bonds

*Written on 28 December 2026, before any result of the comparison was read. At this time, CREST had finished 15 of the 16 complexes and the search 3, and none was scored. Everything above this line is unchanged.*

**Reason.** The last complexes of the trial were scored after the comparison had started. For one of them, IWEWAJ, CREST found none of the twelve conformers, although none of these has a new bond to the metal. The cause is a step of CREST that this page had not considered. CREST compares the bonds of its structures with those of its input and removes structures with any difference (`cregen_topocheck` in `src/sorting/cregen.f90`). Below, this step is called the bond check. It derives the bonds from distances. For a bond to a metal, a change by 0.05 to 0.2 Å can decide whether it counts. In IWEWAJ, the two bonds between zinc and water shorten from 2.27 Å in the input to about 2.13 Å. The bond check does not count them in the input, but in the conformers, and removes all twelve.

**Recount.** The scored runs are counted once more without such conformers (`tools/m10_topology.py`). Each conformer within 3 kcal/mol goes alone through the sorting of CREST, which contains the bond check (`crest input.xyz --cregen one.xyz --ewin 1000`), with the start structure as the input. A conformer that only PyConSolv found and that CREST removes does not count for either program. The conformers that CREST found all count. The window still starts at the lowest conformer of all. A complex without any conformer left is left out and named, and the usual ratio of the other complexes is given for comparison. The start structure is the right reference, because CREST itself stops if its first optimization changes the bonds by the same definition.

**The recount of the trial.**

| Complex | Metal | Removed, only PyConSolv has them | Removed, CREST has them | Ratio | Ratio of the recount | Contact that decides |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| GEMCIM | Cd | 0 of 1900 | 0 of 2008 | 1.81 | 1.81 | |
| OKOJOQ | Cd | 20 of 233 | 1 of 30 | 2.00 | 2.00 | Cd–N, 2.32 to 2.37 Å |
| ANOBUD | Ni | 23 of 36 | 12 of 53 | 1.68 | 1.25 | Br···P between two ligands, 3.13 to 3.15 Å |
| ZICTEO | Au | 9 of 35 | 4 of 51 | 1.45 | 1.32 | Au–O, two oxygen atoms that change places |
| ROYKOI | Ag | 18 of 19 | 0 of 15 | 2.00 | 0.93 | Ag–O, 2.41 to 2.21 Å |
| IJEDUX | Zn | 15 of 18 | 4 of 12 | 2.00 | 1.25 | Zn–O, 2.26 to 2.11 Å or 2.15 to 2.24 Å |
| GEKGOU | Ni | 14 of 15 | 0 of 9 | 2.00 | 1.10 | Ni–C of a carboxylate, 2.34 to 2.41 Å, or Ni–N, 2.26 to 2.31 Å |
| UVOXEJ | Pd | 0 of 3 | 0 of 13 | 1.23 | 1.23 | |
| IWEWAJ | Zn | 12 of 12 | 0 of 0 | 2.00 | none is left | Zn–O, 2.27 to 2.13 Å |
| LULKAH | Ni | 0 of 0 | 0 of 5 | 1.00 | 1.00 | |

*Conformers within 3 kcal/mol, without the correction for saddle points. The distances are examples, first in the input and then in the conformer. LUPTEV, which finished in a later run, is not listed. All eleven of its conformers have new bonds between zinc and nitrogen, and CREST removes all of them.*

With all conformers, the ratio of the trial is 1.67 [1.40, 2.00] for the ten complexes and 1.64 [1.35, 1.99] for the nine that the recount keeps. The recount gives 1.28 [1.06, 1.56]. About half of the lead of PyConSolv in the trial, therefore, comes from the bond check and not from the sampling. Of the 111 conformers that are left out, nine have a new bond to the metal, eight of ROYKOI and one of ANOBUD. The other 102 have the bonds of the input by the definition of PyConSolv, so the ratio without new bonds to the metal does not show this effect.

**What the recount cannot show.** It favours CREST, because it only leaves out conformers that CREST did not find. After the last optimization of the scoring, the bond check would also remove 21 of the 2196 conformers of CREST in the trial. It also does not show how the bond check changes the search of CREST, which goes on with the structures that are left after each round.

**What the results page will say.** The primary endpoint alone decides whether the goal is met, as before, and all other endpoints stay as they are. The recount has no claim of its own. It stands next to the primary ratio wherever the result is given. If the lower limit is at least 1.10 for the primary endpoint, but not for the recount, the result reads: "PyConSolv finds at least 10% more conformers than CREST with its default settings. This is not shown for the conformers that pass the bond check of CREST." The trial is such a case.

**New runs of CREST without the bond check.** CREST has an option that switches the bond check off (`--notopo`) or leaves out single atoms (`--notopo` with a list). A trial with IJEDUX, LUPTEV, GEKGOU and ANOBUD tests whether new runs with this option are a useful comparison, once with `--notopo` alone and once with the metal and its donor atoms in the list. Three of these eight runs are scored. With `--notopo` alone, CREST finds 77% of the conformers of IJEDUX, instead of 40% and 61% in two runs with the default settings. It still finds none of LUPTEV. For GEKGOU, it finds none instead of 39%. All 155 structures that it lists for GEKGOU are other compounds. In the lowest ones, other donor atoms bind to nickel, and their energy is up to 18.4 kcal/mol below that of the lowest conformer. The rule for the new runs was written down before any other of these runs was scored. CREST runs again for the 16 complexes with the setting for which it finds more conformers on average over the four complexes of this trial (if both are equal, `--notopo` alone), but only if this is more than with the default settings (37%). Otherwise, new runs could only make PyConSolv look better, and there are none. A second amendment will report the decision before any result of the comparison is read.

**The earlier comparisons.** In M9, CREST would remove 15 of the 144 conformers of ESEWUU, which have a new bond between gold and nitrogen, and none of the conformers of the other seven complexes. The recount changes the ratio from 1.02 [0.66, 1.57] to 1.01 [0.66, 1.53]. Among the organic molecules of [M8](m8-results.md), CREST would remove none of the conformers of 22 of 23 molecules, of which up to 1,500 each were checked. The exception is F7-6, a molecule with three sulfonic acid groups, where contacts between two sulfur atoms count as bonds. Without this molecule, the ratio of M8 is 1.47 [1.31, 1.65] instead of 1.49 [1.33, 1.67].

**Checksum.** First 16 digits of the SHA-256 sum of the new script: `cf69b26bddfa5fe7  tools/m10_topology.py`. The search and all scripts listed above do not change.

## Second amendment: new runs of CREST without the bond check

*Written on 28 December 2026, before any result of the comparison was read. At this time, CREST had finished all 16 complexes and the search 13, and none was scored. Everything above this line is unchanged.*

**Trial.** CREST ran for the four development complexes of the first amendment without the bond check, once with `--notopo` alone and once with `--notopo` and a list of the metal and its donor atoms. `--notopo` alone switches the bond check off, and with it the check for ligands that have come off. With the list, CREST leaves out all contacts of the listed atoms, still compares all other bonds and still looks for separated ligands.

| Complex | Metal | Default settings | `--notopo` | `--notopo` with the list |
| --- | --- | ---: | ---: | ---: |
| ANOBUD | Ni | 60% | 94% | 85% |
| IJEDUX | Zn | 40% and 61% | 77% | 90% |
| GEKGOU | Ni | 39% | 0% | 0% |
| LUPTEV | Zn | 0% | 0% | 82% |
| **Mean** | | **37%** | **43%** | **64%** |

*Coverage of CREST within 3 kcal/mol, one run each. IJEDUX has two runs with the default settings, which count with their mean. All conformers that at least one of the two programs found are 100%.*

- **`--notopo` alone.** For two of the four complexes, CREST moves on to other compounds. In GEKGOU, all its structures are other compounds, as described above. In IJEDUX, its lowest structure has two other oxygen atoms at zinc and lies 2.5 kcal/mol below the lowest conformer.
- **With the list.** In LUPTEV, CREST now finds nine of the eleven conformers. In all of them, both nitrogen atoms have a new bond to zinc, so no run with the bond check can keep them. In IJEDUX, it finds no other compounds within 3 kcal/mol. In GEKGOU, all its structures are other compounds again, up to 5.0 kcal/mol below the lowest conformer. The list cannot prevent this, because it also leaves out new bonds between the metal and other atoms.
- **PyConSolv against these runs.** The searches of the trial found all conformers of the four complexes. Against CREST with the list, their ratio is 1.17 for ANOBUD, 1.11 for IJEDUX, 2.00 for GEKGOU and 1.22 for LUPTEV. Against the default settings, it is 1.68 for ANOBUD, 2.00 and 1.58 for the two runs of IJEDUX, and 2.00 for GEKGOU and LUPTEV.
- **Cost.** With the list, CREST needs 1.8 times as many evaluations as with its default settings for ANOBUD, 1.1 times for IJEDUX and GEKGOU, and 4.0 times for LUPTEV. In LUPTEV, its lowest energy kept falling, and each time CREST starts another round. The searches were not repeated, and had 23%, 35%, 38% and 10% of the evaluations of these runs.

**Decision.** With the list, CREST finds more conformers on average than with its default settings, and more than with `--notopo` alone. By the rule of the first amendment, CREST, therefore, runs again for the 16 complexes with this setting. Below, these runs are called the control. `tools/m10_control.py` adds the option to the command of the comparison and changes nothing else. The start structures, the program with the fix, the other options, the second attempt after a failure, the judge and the scoring are the same. The searches are not repeated. Of the conformers of a search, those count that it had found within 0.4 times the evaluations of the new CREST run and within its old budget. A complex for which CREST fails twice is left out of the control and named.

**What the results page will say.** The primary endpoint alone decides whether the goal is met, as before. The control has no claim of its own. Its ratio stands next to the primary ratio and the recount wherever the result is given. If the primary endpoint reaches the lower limit of 1.10, but the recount or the control does not, one of these sentences follows the result:

- Recount only: "This is not shown for the conformers that pass the bond check of CREST." The first amendment has fixed this one.
- Control only: "This is not shown for CREST without its bond check around the metal."
- Both: "This is not shown for the conformers that pass the bond check of CREST, and not for CREST without its bond check around the metal."

**The lower of both ratios.** Without the bond check, CREST can move on to another compound and then find no conformer at all, as for GEKGOU. The control alone would count this in favour of PyConSolv. Therefore, the mean is also given with the lower one of the two ratios for each complex, that of the comparison and that of the control. This favours CREST, which has two runs per complex here, and PyConSolv only one.

**When the results are read.** The results of the comparison are read as soon as this amendment is published and all 16 complexes are scored. The control ends later. A script starts its runs and scores them, so the results of the comparison cannot influence it. If the primary result is published before the control has ended, it says so.

**A slow processor.** From 01:37 to about 10:10 on 28 December, the processor of the computer ran at 40% of its base clock, probably in a power-saving mode. One step of a CREST run took 4.7 times as long as before. The conformers and the counted evaluations do not depend on this, but the CPU times do. The CPU times of the two programs are, therefore, only compared for the complexes for which no part of either run lies in this period. These are eight of the 16, two that were finished before and six for which the search started afterwards. If the processor becomes slow again, the same rule holds.

**Checksum.** First 16 digits of the SHA-256 sum of the new script: `caca215fafb806cc  tools/m10_control.py`. The search and all scripts listed above do not change.
