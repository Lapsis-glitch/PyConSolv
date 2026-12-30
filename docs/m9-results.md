# M9 results: metal complexes

**The goal is not met.** On eight transition-metal complexes that were not used in development, PyConSolv finds on average 1.02 times as many conformers within 3 kcal/mol as one default run of CREST 3.1.0 (95% interval 0.66 to 1.57). The lower limit had to reach 1.10. The conformers are minima of the semi-empirical method GFN2-xTB (GFN2) with the implicit solvent model ALPB for dichloromethane. PyConSolv is clearly better for three complexes, about equal for two and clearly worse for three. For one of these, it finds only 4% of the conformers. It uses 25% of the energy evaluations and about half of the CPU time.

The search has been improved since. On the same eight complexes, it now finds 95% of the known conformers on average, compared with 78% for CREST and 72% for the tested version. This is [not a new test](#the-improved-search-on-the-same-complexes), because these complexes showed what to improve. In a [second comparison](m10-results.md) with 16 new and more flexible complexes, the improved version found 1.65 times as many conformers as CREST (95% interval 1.40 to 1.93). Without the conformers that CREST removes because of their bonds, the ratio is 1.41 (1.17 to 1.71) for the 13 complexes that still have any. Against new runs of CREST without this step around the metal, it is 1.43 (1.23 to 1.67), or 1.38 (1.19 to 1.60) with a repeat of one faulty run.

- **Molybdenum catalyst for olefin metathesis:** the search and the simulation in explicit dichloromethane both work, but neither ranks the conformers correctly. GFN2 is wrong by 8 to 18 kcal/mol and the AMBER force field by 4 to 8. For such a complex, use the conformers as starting structures for density functional theory (DFT).
- **Copper complex of a calixarene:** its cage stays open in explicit chloroform, as in the PyConSolv paper. GFN2 binds copper to a methoxy group of the cage, which DFT does not confirm. With 252 atoms, one search is not enough to find all conformers.
- **Methylcobalamin in water:** this complex was not used in development. As in the PyConSolv paper, it has far fewer internal hydrogen bonds in explicit water than in implicit water (2.2 instead of about 5). Two searches with different seeds found no conformer in common, and GFN2 prefers folded conformers, which DFT single points do not confirm. The populations in explicit water have not converged, even after 40 ns.
- **Parametrization:** many complexes used to stop in MCPB.py or got a wrong topology without a warning. The [problems](#problems-found-on-the-way) found here are corrected or named by the program.

The rules of the comparison were fixed beforehand in the [protocol](m9-protocol.md). [The guide](ensemble.md#metal-complexes) describes how to search a complex and which ones the program accepts.

## Comparison with CREST

The ratio of the two shares is 1.02 as a geometric mean over the complexes, with a 95% interval from 0.66 to 1.57. The single ratios are limited to the range from 0.5 to 2, as fixed in the protocol. This helps PyConSolv, because the ratio of TUXLEE is 0.04. Without the limits, the mean is 0.75 [0.27, 2.10].

| Complex | Metal | Atoms | Conformers | CREST | PyConSolv | Ratio | Evaluations | CPU time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ESEWUU | Au | 35 | 140 | 62% | 99% | 1.61 | 40% | 75% |
| TUXLEE | Cd | 49 | 137 | 100% | 4% | 0.50 | 40% | 138% |
| PAWKOQ | Cu | 42 | 128 | 54% | 91% | 1.71 | 40% | 153% |
| LAHYUO | Pt | 50 | 64 | 95% | 98% | 1.03 | 40% | 49% |
| DATWOM | Pd | 63 | 13 | 100% | 62% | 0.62 | 7% | 7% |
| EGEHII | Zn | 50 | 12 | 50% | 100% | 2.00 | 30% | 88% |
| SAWGAB | Ni | 66 | 6 | 100% | 67% | 0.67 | 6% | 24% |
| IBAFEY | Hg | 68 | 4 | 100% | 100% | 1.00 | 40% | 68% |

*Conformers are the estimated number of true minima within 3 kcal/mol. The next two columns give the share that each program found. The last two are the cost of PyConSolv relative to CREST.*

| Conformers | CREST | PyConSolv | Difference in points |
| --- | ---: | ---: | ---: |
| Within 1 kcal/mol | 92.7% | 86.4% | −6.3 [−37.6, 18.7] |
| Within 2 kcal/mol | 83.4% | 82.1% | −1.3 [−34.9, 26.3] |
| Within 3 kcal/mol | 82.6% | 77.7% | −4.8 [−38.0, 25.5] |
| Within 3 kcal/mol, Boltzmann-weighted | 85.3% | 85.8% | 0.5 [−32.9, 28.4] |

The causes were looked for after the results were known:

- **The clean-up with the universal force field (UFF).** This force field prepares all proposals for complexes before GFN2 optimizes them, and it destroys many conformers. The search missed 23 conformers of DATWOM, SAWGAB, LAHYUO, PAWKOQ and ESEWUU. If one cleans up these very structures and optimizes them with GFN2, only one of them comes back. Of 54 conformers that the search had found, 39 do.
- **Contacts between the metal and C–H bonds.** This explains six of the seven conformers that are missing for DATWOM and SAWGAB. In them, a hydrogen atom on carbon lies 1.93 to 1.95 Å from palladium or 1.78 Å from nickel. In the conformers that were found, this distance is at least 2.26 Å. UFF pushes such hydrogen atoms away. DFT does not confirm these contacts. In an optimization of one such conformer of each complex with r²SCAN-3c and the implicit solvent model CPCM for dichloromethane, the hydrogen atom moves away from the metal, from 1.95 to 3.53 Å in DATWOM and from 1.78 to 2.69 Å in SAWGAB. (The second optimization was stopped when its energy changed by less than 0.03 kcal/mol per step.) If GFN2 optimizes these two structures again, they end in conformers that the search had found. In DATWOM, the counterpart without the contact leads to the same DFT minimum: the energies differ by 0.05 kcal/mol, and all distances between atoms agree within 0.07 Å. The comparison is one of GFN2 minima, so these conformers count nevertheless.
- **Hydrogen bonds in the cadmium complex.** Each of the three ligands of TUXLEE has a COOH group that can form a very short hydrogen bond (1.5 Å) to its carboxylate group, which binds the metal. UFF has no hydrogen bonds and opens them. In a test with 40 of the low conformers, only 1 of 83 hydrogen bonds stayed shorter than 2.2 Å when the clean-up held the torsions, and none when it did not. The clean-up left the structures 33 to 87 kcal/mol above these conformers. After an optimization with GFN2, only 7 and 1 of the 40 were the same conformer again. For four other complexes of this test, the structures are 3 to 21 kcal/mol too high.
- **An early end.** The searches of these two complexes stopped after 6 and 7% of the evaluations of CREST, because they had found nothing new for a long time.
- **Little to gain.** CREST finds at least 95% of the conformers of five complexes. Even a program that finds everything would only have reached 1.26 [0.97, 1.64] here. For the other three complexes, CREST finds 50 to 62% and PyConSolv 91 to 100%.

If the other compounds that CREST finds count as missed conformers, the ratio is 1.01 [0.64, 1.59]. After a quarter of the evaluations of CREST, it is 0.98 [0.66, 1.45]. EHAKIH is left out, because CREST refused it twice. The last search, TUXLEE, was finished with a faster filter for unlike structures. The sixth amendment of the protocol describes this. The original search ended two hours after the results had been opened and agrees with the faster one in every digit. The table gives the CPU time of the original search.

The values for each complex are in [m9-coverage.csv](m9-coverage.csv).

## The improved search on the same complexes

**This is not a test.** The search was changed after the results above were known, and these complexes showed what to change. The current version has not been compared with CREST on new ones.

It frees complexes from clashes without UFF, which keeps their hydrogen bonds. It also pulls C–H bonds to the metal and reuses a Hessian from GFN2 ([guide](ensemble.md#recommended-search)). All eight searches were repeated with the same budget. For the table, the conformers that CREST and both versions have found were put together, so the shares differ a little from those above.

| Complex | Metal | Conformers | CREST | Tested version | Current version | After a quarter of its budget | Evaluations | CPU time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ESEWUU | Au | 154 | 56% | 91% | 97% | 85% | 40% | 62% |
| TUXLEE | Cd | 151 | 93% | 4% | 98% | 79% | 40% | 77% |
| PAWKOQ | Cu | 160 | 46% | 78% | 91% | 69% | 40% | 38% |
| LAHYUO | Pt | 66 | 92% | 94% | 95% | 88% | 40% | 35% |
| DATWOM | Pd | 13 | 100% | 62% | 85% | 85% | 10% | 8% |
| EGEHII | Zn | 13 | 46% | 92% | 92% | 77% | 40% | 41% |
| SAWGAB | Ni | 7 | 86% | 57% | 100% | 100% | 39% | 44% |
| IBAFEY | Hg | 4 | 100% | 100% | 100% | 100% | 22% | 21% |
| Mean | | | 78% | 72% | 95% | 85% | | |

*Conformers are the estimated number of true minima within 3 kcal/mol. The last two columns are the cost of the current version relative to CREST.*

The ratio to CREST is 1.28 [0.97, 1.70], with the same limits for the single ratios as above. After a quarter of the budget, which is at most 10% of the evaluations of CREST, it is 1.15 [0.92, 1.44]. The current version uses 31% of the evaluations and 34% of the CPU time (geometric means).

Even on these complexes, the lower limit stays below 1.10. A search that finds everything would reach 1.33 [1.02, 1.72], because CREST finds at least 86% of the conformers of five complexes. A new test, therefore, needs new complexes, and more flexible ones.

The current version lacks 46 of the conformers that the others have found. Of these, 26 are close relatives of conformers that it has: they differ from one of them by less than 30° in every angle that the search compares. The two that are missing for DATWOM and the one for EGEHII are of this kind.

## Three complexes from the literature

These are the metal complexes of the [PyConSolv paper](https://pubs.acs.org/doi/full/10.1021/acs.jcim.3c00798). The first two were used during development, so they prove nothing about new complexes. The third one, methylcobalamin, was not.

### Molybdenum catalyst for olefin metathesis

Mo(N-2,6-Me₂C₆H₃)(CH-*t*Bu)(IMes)(OTf)₂ has 97 atoms. The paper simulated it for 100 ns in dichloromethane, found the triflates to be the most flexible ligands, and compared the result with CREST. Enhanced sampling, which it names as a possible next step, is what `--explicit` adds.

**Search.** With 12,000 evaluations in GFN2 and implicit dichloromethane, the search finds 58 conformers within 6 kcal/mol. Two earlier versions listed 44 and 41. The lowest energies of the three runs agree within 0.02 kcal/mol. Of the 24 conformers below 3 kcal/mol that they found together, the current version lists 21 and the earlier ones 11 and 17, so this budget is too small to find all of them. In 55 of the 58 conformers, a triflate is bound through two oxygen atoms. In the DFT minimum, both are bound through one, and the literature describes neutral bistriflates of this kind as [five-coordinate](https://doi.org/10.1021/jacs.9b02092). The option `--no-new-bonds` leaves out structures in which GFN2 has made such a bond. With it and the same number of evaluations, the search finds 14 conformers with one bound oxygen atom per triflate instead of three. Two earlier versions listed 14 as well, and all three agree on the five conformers below 3 kcal/mol.

**GFN2 ranks this catalyst wrongly.** The paper had already found it less suitable here. Four structures were relaxed with DFT and with both fast methods:

| Structure | Triflates in DFT | DFT, implicit CH₂Cl₂ | GFN2, implicit CH₂Cl₂ | DFT, vacuum | g-xTB, vacuum |
| --- | --- | ---: | ---: | ---: | ---: |
| Published structure | one oxygen each | 0 | 0 | 0 | 0 |
| Lowest one in g-xTB | one bound through two oxygens | 2.3 | −5.9 | −0.9 | −5.3 |
| Second lowest one in GFN2 | one bound through two oxygens | 4.6 | −12.7 | 0.6 | −4.1 |
| Lowest one in g-xTB with one oxygen each | opposite each other | 5.9 | 24.2 | −0.9 | −3.6 |

*Energies in kcal/mol relative to the first line. DFT is r²SCAN-3c at geometries from BP86-D3/def2-SVP with CPCM.*

GFN2 is off by 8 to 18 kcal/mol. It puts the published structure 13 kcal/mol above its lowest conformer, so the search does not list it. g-xTB is closer to DFT, but only works in vacuum, and the solvent alone shifts these energies by 3 to 7 kcal/mol. For this catalyst, the conformers of the search are, therefore, only starting structures, not a ranking. With `--dft`, the program now optimizes the input as well, so that a user notices such a case.

**Parameters.** MCPB.py writes the DFT lengths and angles into the topology as equilibrium values, although the non-bonded forces of the simulation pull on them, too. In solution, the Mo–O bonds were, therefore, 0.12 and 0.18 Å shorter than in the DFT minimum. The terms at the metal were fitted again, so that the minimum and the fluctuations of the force field agree with DFT.

**Explicit dichloromethane.** Two independent simulations with 27 copies each ran for 20 and 30 ns. They had different seeds and started from the conformers of different searches. Five states hold 99% of the population in this force field. The main one has 71% (95% interval 65 to 77%, from all six groups of copies), the others 13, 6, 4 and 4%. The two runs differ by 4% of the population. For this comparison, both runs were divided into states in the same way. In this division, the population of a state differs by up to 10 percentage points between two groups of copies in the first run and by up to 14 points in the second one. After 10 ns, the second run was not converged yet. Its groups still differed by up to 45 points, and it differed from the first run by 22%. The difference between the groups is, therefore, a useful warning. On its own, each run makes its own division, which gives 76 and 86% for the main state. In these divisions, the groups differ by at most 7 points, and by 18 points in the second run after 10 ns.

As in the paper, the triflates move most. In the first run, they turn about the Mo–O bonds with standard deviations of 54° and 47°, compared with 21° for the carbene, 16° for its mesityl groups and 13° for the alkylidene. In about 10% of the population, the carbene is turned over. The paper saw this with CREST, but not in 100 ns of plain dynamics. On average, the bonds to the metal are within 0.03 Å of the DFT minimum, and the angles at the metal and its donors within 6°, except for two (13° and 9°).

**DFT contradicts these populations.** One typical structure of each state was relaxed with g-xTB and calculated with r²SCAN-3c in implicit dichloromethane:

| Population in the simulation | 71% | 13% | 6% | 4% | 4% |
| --- | ---: | ---: | ---: | ---: | ---: |
| DFT, kcal/mol | 2.7 | 5.7 | 8.0 | 0 | 7.5 |
| Force field, kcal/mol | −1.4 | −1.1 | 0.5 | 0 | −0.1 |

*Relative to the first state with 4%, to which the published structure belongs. That structure is another 0.4 kcal/mol lower in DFT. Other structures of the same states differ from these values by up to 1.5 kcal/mol in DFT and 1.9 kcal/mol in the force field. The DFT energies are single points at the geometries of g-xTB. In [later tests with other complexes](m10-results.md#the-lowest-conformers-with-dft), optimizations with DFT changed such differences by up to 20 kcal/mol, there at geometries of GFN2. The force field was used with an implicit solvent of the same dielectric constant.*

The simulation samples its force field well, but the force field is wrong by 4 to 8 kcal/mol. The solvent is not the main reason. In vacuum, DFT puts the published structure at least 2.5 kcal/mol below the three largest states, too. MCPB.py sets all torsion terms at the metal to zero, so only non-bonded forces decide how the triflates turn. The numbers above are, therefore, a test of the sampling, not a prediction for the catalyst. If each population is corrected by the difference between DFT and the force field, the state of the published structure holds 97 to 99%, depending on which structures are compared. Even if DFT favoured it by 1.5 kcal/mol too much, it would still hold at least 73%. The program now names the bonds without such terms and asks for a comparison with DFT.

The populations also hold only for conformers in which each triflate is bound through one oxygen atom. The topology does not fit the others, so the simulation says nothing about them. It also depends on the parameters. Of five sets that were fitted in different ways, a rule written beforehand selects another one after 1 ns. In that one, a triflate folds onto the metal in 73% of the frames, although it does not in the DFT minimum. With 3 ns, the set used here violates the rule least, so it was chosen against the letter of the rule.

### Copper complex of a calixarene

The copper(I) iodide complex of a phenanthroline-bridged calix[8]arene has 252 atoms. In the paper, its cage collapses with CREST, GFN2 and implicit chloroform, but stays open in explicit chloroform, as catalysis requires.

**Search.** Together, four runs in GFN2 and implicit chloroform found 54 conformers within 6 kcal/mol of the lowest one. The longest run, with 40,000 evaluations, has 39 of them. Two runs of earlier versions, with 10,000 evaluations each, have 24 and 14. The fourth run used `--no-new-bonds` and 20,000 evaluations. It found 8 conformers that no other run has. One of them is the lowest of all, 1.0 kcal/mol below the lowest one of the longest run. For a complex of this size, the list of a single run is, therefore, not complete. The published structure relaxes to a conformer that GFN2 puts 7.4 kcal/mol above the lowest one. The energies of the whole complex have not been compared with DFT.

In 46 of the 54 conformers, copper also binds a methoxy group of the cage (Cu–O 2.3 to 2.5 Å). In the published DFT structure, the shortest of these distances is 2.83 Å. DFT does not confirm this bond. In a model of 46 atoms cut from the lowest conformer of the first run, it opens from 2.36 Å in GFN2 to 3.27 Å with PBE0-D3, the method of the paper, and to 3.93 Å with r²SCAN-3c. In the lowest conformer of all runs, two methoxy groups are close to copper. The shorter distance is 2.51 or 2.60 Å, depending on where the optimization ends. The first one counts as a bond and the second one does not, so the number of such bonds is only approximate.

The cage closes a little around the copper atom as well. In the lowest conformer, opposite rings come as close as 7.3 Å, compared with 8.4 Å in the DFT structure. This may be the collapse that the paper describes. The cage as a whole keeps its size: the radius of gyration of the centres of its eight rings is 5.7 to 6.1 Å, compared with 5.9 Å in the DFT structure. Cages that were squeezed to 5.2 Å with an external force open again when GFN2 optimizes them.

**Explicit chloroform.** In 30 ns with 27 copies, the cage stays open. The radius of gyration of the centres of its eight rings is 6.1 Å on average. After the first nanosecond, it is between 5.5 and 6.5 Å in 99.8% of the frames, also in the copies that started at 5.0 to 5.2 Å. The mean lengths of the Cu–N and Cu–I bonds agree with DFT within 0.03 Å.

The simulation does not tell where the copper iodide prefers to be. In the published structure, it is inside the cage. The nine copies that started from conformers of the search had it there and kept it. In the 18 copies that started from random structures, it was outside at first. One of them took it in within the first 5 ns, and no other one did in the next 25 ns. The populations, therefore, depend on the starts, and the groups of copies have almost no conformer in common. The program reports this as a `group_distance` of 100%.

### Methylcobalamin

Methylcobalamin, vitamin B₁₂ with a methyl group at cobalt, has 183 atoms. It carries six amide side chains and the nucleotide loop, which closes a ring of 19 atoms through cobalt. In the paper, implicit solvent folds the complex with many internal hydrogen bonds, and explicit water does not. The [plan](m9-protocol.md#third-example-methylcobalamin) of this example was published before the first run. Its criteria gave these results:

| Criterion | Result | Met |
| --- | --- | --- |
| The lowest energies of two searches agree within 0.1 kcal/mol | They differ by 2.5 kcal/mol | no |
| In explicit water, the share of each torsion well differs by less than 10 percentage points between any two groups of copies | Up to 47 points after 10 ns and 76 after 40 ns | no |
| In explicit water, the complex has at most half as many internal hydrogen bonds as in the search | 2.2 instead of 5.0 and 4.7 | yes |
| The mean Co–C and Co–N lengths are within 0.03 Å of the crystal structure | They differ by up to 0.026 Å | yes |

**One search is not enough.** Two searches with 40,000 evaluations each differ only in their seed. They list 145 and 102 conformers within 3 kcal/mol of their lowest one, but none is in both lists. The second search ends 2.5 kcal/mol lower. Of the 105 conformers within 3 kcal/mol of the lowest one of all, the first search lists only 3. The reason is the nucleotide loop. Its energy is only low after the side chains have adapted to its shape, and both searches keep to the first shapes for which this succeeds. In the first search, 89% of the minima have the same shape of the loop, with all torsions within 60°. It also had random starting structures with the best shape of the second search, but never optimized any of them. The program gives two warnings here. It found 34 and 98% of the lists only in the second half of the searches, and the input is far above the lowest conformer. For a complex with such a ring, compare searches with different seeds.

**A new step was tested, but not adopted.** It adapts the side chains to all promising shapes of the loop, not only to the first ones. With it, the same two seeds and the same budget lead to the same lowest conformer, 9.1 kcal/mol below that of the crystal, and the two lists have 81 conformers in common. Of the 339 conformers within 3 kcal/mol of the lowest one that all four searches found together, the searches with this step list 43 and 47%, compared with 1 and 30% without it. However, the second seed ended 0.4 kcal/mol lower without the step. Of the three rules for the energies, two were met: the first seed ended lower than before, and the two seeds ended closer together. The third one, that no seed may end higher than before, was not met. All three were written before the searches had found their first conformers. The step is, therefore, not part of the program, and the planned test with 14 other complexes was not run. Its constants were taken from methylcobalamin, so these numbers say nothing about other complexes.

The lowest conformer of all has the same shape of the loop as the one that both searches with the step reach, but differs from it in three side chains. Of the 25 conformers within 1 kcal/mol of it, these searches list only 3 and 5. Two searches that end at the same conformer are, therefore, no proof that it is the lowest one.

**GFN2 prefers folded conformers.** In both lists, every conformer has at least four internal hydrogen bonds. The conformer of the crystal has none. GFN2 puts it 7.0 and 9.5 kcal/mol above the lowest conformer of the two searches, so they do not list it. DFT does not confirm this. The comparison was not part of the plan:

| Conformer | Hydrogen bonds | GFN2 | DFT |
| --- | ---: | ---: | ---: |
| Crystal | 0 | 0 | 0 |
| Lowest one of the second search | 5 | −9.5 | −1.1 |
| Lowest one with loop shape 2 | 7 | −7.4 | 0.1 |
| Lowest one of the first search | 6 | −7.0 | 0.1 |
| Lowest one with loop shape 4 | 5 | −6.4 | 2.8 |
| Lowest one with loop shape 5 | 6 | −6.3 | 0.0 |
| Lowest one with loop shape 6 | 6 | −6.1 | 1.4 |

*Energies in kcal/mol in implicit water, relative to the conformer of the crystal after an optimization with GFN2. The other rows are the lowest GFN2 minima for each of the six best loop shapes in both searches. DFT is r²SCAN-3c with CPCM at the geometries of GFN2. An optimization with DFT can change such differences considerably, as [later tests with other complexes](m10-results.md#the-lowest-conformers-with-dft) show.*

Compared with the conformer of the crystal, GFN2 puts these six 6 to 9 kcal/mol too low. This error has two parts, as the lowest and the median minimum with each number of hydrogen bonds show:

| Hydrogen bonds | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Error of GFN2, median minimum | −2.2 | −1.7 | −1.9 | −3.6 | −3.7 | −7.2 |
| Error of GFN2, lowest minimum | −2.7 | −6.1 | −9.1 | −9.9 | −7.7 | −7.8 |

*Energy of GFN2 minus energy of DFT, both relative to the conformer of the crystal, in kcal/mol. Median and lowest refer to the energy in GFN2.*

For the median minima, GFN2 is too low by 3.4 kcal/mol on average, and by the most for six hydrogen bonds. For the lowest minima, the mean error is 7.2 kcal/mol. A larger error is expected there, because a search on the GFN2 surface ends in the structures whose energy GFN2 underestimates the most. The lists of the searches are, therefore, starting structures for this complex, not a ranking.

**Parameters.** The pipeline made the topology in 43 minutes with 8 processes. Its terms at cobalt come from a region of 67 atoms, so no Hessian of the whole complex was necessary. This run also revealed errors of the program, which are described [below](#problems-found-on-the-way) and corrected. The searches and the simulations used the version before these corrections, which do not affect their results.

**Explicit water.** Three groups of nine copies ran for 10 ns each, the shortest time that the plan allows, and then for up to 40 ns, because they did not agree. The first group started from the lowest conformers that the first search had found after about 70% of its evaluations, and the other two from random structures.

On average, the complex has 2.2 internal hydrogen bonds (2.3, 2.0 and 2.3 in the three groups), compared with 5.0 and 4.7 in the two searches. This confirms what the paper reports. The average was the same after 10 ns. The amide side chains account for the difference: they take part in 0.8 of these bonds, compared with 3.0 in both searches. Most of the others are inside the nucleotide loop, where the hydroxy group of the ribose binds the phosphate in 88% of the structures. Three more simulations, which were not part of the plan, agree: a repeat of 10 ns with another seed and at most 600 K has 2.0 hydrogen bonds, and two ordinary simulations of 20 ns from the crystal structure have 1.9 and 1.6.

The populations have not converged, so this page does not give them. From 10 to 40 ns, the largest difference between the groups fell from 47 to 29 percentage points for the side chains, but rose from 41 to 76 for the loop. Each group prefers other shapes of the loop. After both times, 15 of the 56 torsions differ by more than 10 points. The number of round trips says little here: there were 238 in 40 ns. In the repeat with at most 600 K instead of 900 K, the copies return from the highest temperature four times as often, but its groups differ even more after the same 10 ns, by up to 75 points.

Only 6 of the 247 conformers of the two searches appear in the simulation with every torsion in the same well. This comparison is strict, as even the structures of one group appear in another one in only 17 to 33% of the cases. For half of the conformers, the closest structure of the simulation differs in at most 2 torsions, and for all of them in at most 5.

The bonds at cobalt are no independent evidence. The topology contains the lengths of the crystal structure, and the simulation shifts its equilibrium lengths until the mean lengths agree with them. In the two ordinary simulations, which lack this correction, the bond to the benzimidazole is 2.32 Å long instead of 2.16 Å.

**The nucleotide loop in solution.** According to the [NMR study](https://doi.org/10.1002/(SICI)1522-2675(19991006)82:10%3C1596::AID-HLCA1596%3E3.0.CO;2-K), the loop has another shape in solution than in the crystal, and a water molecule is bound to three groups of it. The simulation agrees with the first point: in only 0.2% of the structures are all torsions of the loop within 60° of those in the crystal. It does not show a firmly bound water molecule. In 5 ns that followed the first 10 ns, one is within 3.5 Å of all three groups named in the plan in 7% of the structures (10, 3 and 8% in the three groups of copies). In 5 ns after the 40 ns, this share is 15% (20, 9 and 17%). One is close to at least two of them in 53 and 64%. The NH group often binds the phosphate directly instead (41%). Only the abstract of the study was available, so its three groups may be others.

## Problems found on the way

- **What counts as another compound.** At first, a change of the angle between two donors by more than 40° did. All low conformers of a nickel complex bend by more, although every donor keeps its place. Now a donor has left its place if the bonds to the metal fit the input better after two donors have been exchanged.
- **Holes in GFN2.** For an iron complex, the energy falls by thousands of kcal/mol while the donors move into the metal. Such an optimization now ends as soon as a donor is closer than any real one, after 69 instead of 200 evaluations.
- **Similar starts.** Force-field minima that resembled another one were dropped for good. For a zinc complex, 7 of 80 dropped ones led to conformers that a short search had not found. They now get another chance later in the search.
- **An alkylidene swings.** In the conformers of the molybdenum catalyst, its torsion angle to the imido ligand runs from −32° to 41°. The simulation held it at a single angle. Now it moves freely in the range that the conformers show.
- **One arrangement per topology.** An AMBER topology fixes the angles between the donors. Conformers with another arrangement cannot be simulated with it and are now listed instead of being forced into it. The same holds for the angles at the donors, such as Mo–O–S.
- **Random starts in the wrong place.** Two of the three groups of copies start from random structures. For the molybdenum catalyst, some of them had their donors up to 100° away from the topology, which then trapped them there. The groups disagreed for this reason alone. Random starts now have to fit the topology, too.
- **Equal atoms with unequal charges.** The restrained fit to the electrostatic potential (RESP) uses only one conformer. The three methyl groups of the *tert*-butyl group differed by 0.17 e, although they are equivalent in solution. A simulation now uses their mean.
- **ORCA moves more than the hydrogen atoms.** In a regional model, only these should relax. The option of ORCA for this leaves out angles of 180°, so a ligand of a square-planar platinum site bent by 1.6°. It can also shift and turn the whole model. The pipeline refused the finished calculation, even for the example in its own guide. It now fixes every other atom explicitly. ORCA 6 also moves the origin before it writes a Hessian, which is now taken into account.
- **Zero force constants.** MCPB.py writes zero where the Hessian gives a negative constant, for example for iodide at copper(I). The pipeline noticed this in a regional model only after the calculation of the full structure. It now checks each region when it is finished, and warns in jobs without regions. Many such terms do no harm, because others hold the same atoms. A harmonic estimate finds the rest, and only these are named.
- **Missing ligand parameters.** `parmchk2` sees each ligand without its metal and writes zeros where the general AMBER force field (GAFF) has no parameters, for example for the angle to hydrogen at the alkylidene carbon of the molybdenum catalyst. The pipeline went on without a word. In a simulation, this hydrogen atom then left the plane of the double bond by 44° on average. The pipeline now names these terms.
- **Strained bonds to the metal.** MCPB.py takes the bond lengths in a topology from DFT, but they do not hold in solution, because the non-bonded forces pull on these bonds, too. In [W(CO)₅(PMe₃)], the W–P bond was 0.36 Å too short. A simulation now shifts the equilibrium lengths while it equilibrates. With the topologies as the pipeline writes them, all bonds to the metal are then within 0.01 Å of DFT for this complex, cisplatin and the molybdenum catalyst, and within 0.02 Å for the calixarene.
- **Bonds that only GFN2 makes.** Nothing in the output told that 40 conformers of the molybdenum catalyst have an additional Mo–O bond. The program now says how many conformers have such bonds, and the result files name them.
- **Hours for charges that nobody used.** The pipeline optimized every ligand with the semi-empirical method AM1, and RESP charges then replaced the result. For the calixarene, this step took 3.1 hours in the paper. It now takes 3 s. The topology of the molybdenum catalyst stays exactly the same.
- **Force-field starts of large complexes.** The minimizer stopped after 2,000 steps, and starts that had not converged were lost. With 252 atoms, these were 10 of 11. The limit now grows with the size of the complex, and 14 of 15 starts are kept. Complexes with up to 80 atoms are not affected.
- **An independent review.** A second reviewer, also an AI model, tested the simulation of complexes with models of its own and found ten more problems. The analysis would have needed 245 GB of memory for PdCl₂(PPh₃)₂, where 11 MB are enough. A topology without one of the bonds to the metal was accepted. An alkylidene could start in the wrong orientation. The force that holds such ligands made simulations of slightly bent imido ligands unstable. All ten are corrected. The populations on this page do not change.
- **Missing and wrong bonds.** The pipeline recognizes bonds by a table of radii. The radius of boron was missing there, so ligands such as borohydride fell to pieces. Some bonds to a metal are too long for the table, for example W–P bonds of 2.5 Å. If a ligand had no other bond to the metal, MCPB.py stopped after all QM calculations. Both cases work now. If a ligand seems to lack only some of its bonds, the pipeline names these, together with the lines that add them. For gold, silver and cadmium, the radii were so large that they reached atoms 3 Å away. The carbon atom of a chelating carboxylate was often bound to the metal as well. In 4,832 complexes with one metal atom and up to 110 atoms from the development file, the share with the right number of bonds to the metal rises from 72% in version 1.1 to 79%. GAFF has no parameters for boron, so AMBER jobs still end there, but the pipeline says so before the QM calculations.
- **Elements that stopped the pipeline.** MCPB.py takes the second of two iridium atoms for iodine, and it divides by zero if two atoms that it counts as metals are bound to each other. The pipeline counted bromine as a metal and gave selenium the radius of its anion, which reaches atoms 3.7 Å away. Jobs with bromine, therefore, failed even if it was only a substituent of a ligand. Of 14 small complexes with arsenic, selenium, silicon or two metal atoms, 11 stopped in MCPB.py. All 14 now give a complete topology. For five of them, the Hessian gives no force constant for some angles at the metal, which the pipeline names. In test simulations of 50 ps, all 14 stay together, but the selenium ligands of two of these five tilt freely. These tests used GFN2 in place of DFT.
- **Eight bonds per atom.** LEaP makes no more than that and drops all further ones without an error. One in seven complexes of the development file has more, above all with cyclopentadienyl and arene ligands. The topology then lacked the last bonds in the list, for example those to a whole ligand. The pipeline now leaves out bonds to ring atoms instead, whose neighbours hold them. In a test with a tungsten complex, such an atom stays at 2.35 ± 0.07 Å, compared with 2.35 ± 0.05 Å for those with a bond. Where this is not possible, the job stops. A second independent review found this and eight more problems in the pipeline.
- **Errors in the corrections.** A third independent review found ten more problems. Most of them were in the corrections above or left open by them. Hydrogen atoms on silicon lost their bonds. MCPB.py bound silicon, arsenic and selenium to their second neighbours, too. The terms of a second metal were taken for those of a ligand, so [Mn₂(CO)₁₀] kept an angle without a valid force constant, and its test simulation crashed. Metals that are held together only by hydrides came apart, and tellurium or antimony in a chelate stayed unbound. All ten are corrected. `--no-new-bonds` stopped optimizations at contacts that would have opened again, and lost 81 of 418 valid minima of three complexes. With the new rule it loses none of them, and still saves 14% of the steps.
- **Cuts through double bonds.** `--fragment` and `--independent` cut ligands at a given distance from the metal. With the default radius, this went through a double bond in 152 of 1,681 complexes with 60 or more atoms from the development file, so that C=O became C–H, for example. In 58, a piece of a ligand lost its connection to the metal, and MCPB.py stops at such pieces after the QM calculations. With the new rules, 5 of these cuts and none of the loose pieces remain. Of 12 such complexes, the old version finished two and the new one all.
- **Long searches that waited.** A filter sorts out unlike structures before they are compared exactly. It was off for complexes with many equivalent atoms. In a search with 280,000 evaluations, the workers, therefore, waited three quarters of the time. The new filter is on for all molecules and gives the same results.
- **Conformers missing in the output.** The search tells conformers apart by their shape and by their energy (0.5 kcal/mol). When the program wrote its list, it compared only the shapes. If two minima have almost the same heavy atoms, the higher one was, therefore, lost, such as those with another Cu–O bond in the calixarene. The lists of the blind test lack 11 of 420 conformers for this reason, but none for the three complexes for which PyConSolv is clearly worse. Those of the 23 organic molecules lack 67 of 71,112. These comparisons are not corrected, because their code was frozen. The program now lists all conformers.
- **Interrupted searches.** After Ctrl+C, or when the system had killed a worker for lack of memory, a search waited forever. With large jobs, the process pool of Python 3.10 does so as well. The program now ends its workers itself. The same command continues the search, also with fewer workers, and gives the same result as without interruption.
- **Contacts under another number.** In some complexes, a C–H bond touches the metal in the input already, so this is not a new bond. The search numbers equivalent atoms anew, but it compared these contacts by the numbers of the atoms. With `--no-new-bonds`, it, therefore, dropped valid conformers of 10 of 19 such complexes from the development file, for one of them also without this option. Contacts are now compared by their kind. A fourth independent review found this. It also found that a search waited forever if it was interrupted while its workers started, and that the tests overlooked 14 of 45 deliberate errors. Now the interrupt waits for the workers, and new tests notice all 14. No result on this page changes.
- **Starting structures that never passed.** The search checks its random starting structures before it optimizes them. For 24 of 1,205 complexes with up to 70 atoms from the development file, all of them failed, mostly for three reasons. UFF sets the ideal angle at halogens to 180°, and RDKit divides by the sine of this angle. The energy, therefore, exploded at every halide between two metals and at every halogen atom that binds a metal from a carbon atom. The Lewis structure of isocyanide ligands has a C=N double bond, and the search tried to keep its cis or trans form, although these ligands are nearly straight. RDKit twists biaryl ligands in chelate rings as if they were free, and the search took the result for another stereoisomer. With the corrections, 2 of the 1,205 complexes are left, and 98.6% of the random structures pass, compared with 95.6% before. Of 224 complexes with 71 to 130 atoms, which were checked later, all have usable random structures, and 98.1% of the structures pass. Some searches had ended without any conformer, such as those of an isocyanide complex of platinum and of a zinc dimer with two chloride bridges in water. The searches on this page do not change, because none of their complexes has such a group.
- **Distorted input.** The search recognizes other isomers by a comparison with the input. This went wrong if the input itself is far from a regular shape. If the double bond of an imine is twisted there, the same twist to the other side counted as another isomer. If one donor is far out of the plane of a square, the square itself did. If an atom is just too far from the metal to count as bound, `--no-new-bonds` dropped all conformers in which it comes a little closer. The search now compares with the nearest regular shape and gives the bonds more room if the input is distorted. For four donors at a metal with eight d electrons, this shape is a square, unless the input is almost a tetrahedron. It also accepts every angle of a double bond with two equal groups at one end, because no angle makes another isomer of it. Of 9,504 complexes with up to 70 atoms from the development file, 454 have such a double bond or such a metal centre. The old and the new version searched 28 of these with up to 60 atoms, chosen at random, with 1,000 GFN2 evaluations each. Of the 129 conformers within 3 kcal/mol that they found together, the old one had 93 and the new one 112. In four complexes, the lowest conformer of the old version was 0.4 to 4.1 kcal/mol too high, and in a fifth it had found none. No result on this page changes.
- **Random complexes.** To see how the search copes with unusual input, it was run for 323 random complexes with 20 to 60 atoms from the development file, with 400 GFN2 evaluations each. The program refused 118 of them, 108 because of ligands bound through neighbouring atoms or metal–metal bonds. Of the other 205, 203 gave conformers. For one, GFN2 turned the input into another compound, which the program said. The last one contains selenium in a form for which UFF has no parameters. Of 13,300 complexes with up to 70 atoms, 86 with selenium or arsenic were refused for this reason. They are now accepted, with the parameters that UFF has for other forms of these elements.
- **Errors in the last corrections.** A fifth independent review found three errors in the corrections of the starting structures and of distorted input. One of them is in commit `511925a` of this repository. That version lets the axis of every biaryl ligand turn if it lies in a chelate ring of six atoms. With four substituents next to it, however, the two forms of such an axis are different compounds, for example in complexes of 1-(2-diphenylphosphino-1-naphthyl)isoquinoline (QUINAP). In small models, GFN2 gives a barrier of 23 kcal/mol for the turn, compared with 10 to 11 kcal/mol for three substituents. Of the 23,169 complexes in the development file that the search accepted at that time, 4 have such an axis with four substituents. For them, the list of that version can contain conformers of the other isomer. The surveys of the search had missed this, because they only covered complexes with up to 70 atoms. The other two errors were corrected before they were published. They concerned cis and trans isomers at nickel(II) if the input is closer to a tetrahedron than to a square, and equal ligands of which the input twists only one beyond the limit. The review also found that the tests overlooked nine deliberate errors in these rules. New tests notice all 41 that were tried. No result on this page changes.
- **Double bonds without a cis and a trans form.** The search kept the form of some double bonds that have none. These are the bonds of M=N=C groups with a slight bend at the nitrogen atom, those of slightly bent allenes, and P=N bonds at a phosphorus donor. They turn easily, so what looks like the other form is the same compound. Of the same 23,169 complexes, 65 have such a bond. Of their random starting structures, 82% passed before, and 98% pass now. Searches of 12 of them, with up to 70 atoms and 1,000 evaluations each, found 110 conformers within 3 kcal/mol of the most stable one. The version before found 69 of these, the new one 87.
- **The atom between two donors.** The search refuses ligands that are bound through neighbouring atoms. In carboxylates, nitrates, sulfonates and similar chelates, the atom between the two donors is so close to the metal that the search counted it as bound, too. It, therefore, refused many complexes with these common ligands. An atom now only counts as bound if it has room for another bond. A flat carbon or nitrogen atom with three neighbours has this room above and below its plane, but not at its sides. An atom with four neighbours has none, unless it is a silicon, phosphorus or arsenic atom that is closer to the metal than its neighbours. Atoms on opposite sides of a small ring, such as the phosphorus atoms of a chelating diphosphinoamine, do not count as bonded to each other any more. Of the 34,970 complexes in the development file, the search now accepts 24,372 instead of 23,169, among them all that it accepted before. For 89.1% of the 34,970 complexes, the metal has as many bonds as the database gives for the crystal structure, compared with 86.7% before. Of the random starting structures of 567 newly accepted complexes with up to 130 atoms, 98.4% pass, and one complex has no usable ones. Searches of 24 newly accepted complexes with 31 to 70 atoms, chosen at random, all gave conformers. Of the 118 random complexes that were refused in the test above, 9 are accepted now. The pipeline uses the same rule for bonds that its table of radii misses. It now has the right number of bonds for 87.2% of 32,164 complexes with up to 110 atoms, compared with 86.8% before. The searches on this page do not change.
- **Amber missing after the DFT.** The pipeline had calculated the parameters of methylcobalamin and then failed at the equilibration, because Amber was not loaded. It had not checked this before the DFT calculations. With Amber loaded, it refused to continue, because the module of Amber changes `AMBERHOME`, which counted as a changed setting. Without the GPU version of Amber, every equilibration failed. The pipeline now names a missing program before the DFT calculations, continues at the equilibration, and uses the CPU version if there is no other. The equilibration of methylcobalamin then took 36 minutes with 8 processes.
- **Searches that did not end after an error.** If a worker of the search failed, the program printed the error, but its process could stay forever. Two of its threads closed the same connection to the workers at the same time. A lock now prevents this.
- **Convergence of many torsions.** The simulation compared its groups only by whole combinations of torsion wells. Methylcobalamin has so many combinations that two groups share few of them, even if every single torsion has converged. Two ordinary simulations of 10 ns differ by 96% of the population in this comparison, but only 12 of the 56 torsions differ by more than 10 percentage points. The program now compares the single torsions as well.

## Limits

- Eight complexes, one run of each program, 35 to 68 atoms and 5 to 10 torsions.
- Only closed-shell complexes, without ligands bound through neighbouring atoms such as alkenes and cyclopentadienyl, and without metal–metal bonds. Of the 34,970 closed-shell complexes in the development file, the search accepts 24,372 (70%). It refuses 28% because of ligands bound through neighbouring atoms, and 2% because it finds no Lewis structure or no bond to a part of the complex.
- The comparison says how completely the programs find the minima of GFN2, not how good these are. GFN2 is less accurate for metals than for organic molecules.
- Isomers count as other compounds, even if they interconvert in solution.
- If a ring of a large complex flips, its heavy atoms can move by less than the 0.25 Å that separate two conformers. If the energies also differ by less than 0.5 kcal/mol, the list has only one of the two. In the searches of random complexes, this concerns 13 of 840 conformers (1.6%).
- An AMBER topology is made from one geometry and favours conformers near it. It has no torsion terms at the metal, so compare the main conformers with DFT if a ligand can turn there. Methyl groups at a metal, Si, As or Se become about 5° too flat, because Antechamber treats their carbon atom as planar.

## Reproduction

The scripts are in `tools/`, the raw data in `runs/m9/`, which is not part of the repository. The code that was frozen for the comparison is in `runs/m9/source-2026-12-24.tgz`. Its search is the same as in commit `5d308c4`. Run them from the repository root with `PYTHONPATH="$PWD/src:$PWD/tools"` in an environment with tblite 0.8.0 and xTB 6.7.1. `JOBS` and `WORKERS` do not change the results.

| Step | Command |
| --- | --- |
| Complexes | `python tools/m9_panel.py 3 10 runs/m9/held-out`, with the files of tmQM in `runs/m9/tmqm` |
| CREST | `python tools/m9_compare.py crest runs/m9/held-out JOBS 4` |
| Searches | `python tools/m9_compare.py search runs/m9/held-out 0.4 JOBS WORKERS` |
| Scoring | `python tools/m9_compare.py verify runs/m9/held-out WORKERS`, then `python tools/m9_compare.py table runs/m9/held-out docs/m9-coverage.csv` |

The repeated searches of the improved version and the common list of conformers are in `runs/m9/improved`. The search of commit `9018e97` gives the same results. The searches of the 28 complexes with distorted input are in `runs/m9/distorted`, those of the 12 complexes with double bonds that have no cis and no trans form in `runs/m9/turning-bonds`, and those of the 24 complexes with chelates in `runs/m9/chelates`. The calculated barriers of biaryl axes are in `runs/m9/axis-barriers`.

The three complexes from the literature are in these folders of `runs/m9/`. Each has the files with the settings. The simulations of the first two used topologies whose terms at the metal were fitted by hand. To repeat one with a version from `05790d3` on, add `"correct_lengths": false`.

| Folder | Content | Version |
| --- | --- | --- |
| `examples/mo-gfn2` | Molybdenum catalyst, first search | before the first commit |
| `examples/mo-gfn2-2` | Second search | `8a0b6d1` |
| `examples/mo-gxtb` | Search with g-xTB in vacuum | `9759154` |
| `examples/mo-gfn2-no-new-bonds` | First search with `--no-new-bonds` | `5cb975a` |
| `examples/mo-gfn2-no-new-bonds-2` | Repeat with the corrected option | `cfc61b2` |
| `examples/mo-gfn2-4` | Latest search | `9018e97` |
| `examples/mo-gfn2-no-new-bonds-4` | The same with `--no-new-bonds` | `9018e97` |
| `examples/mo-dft` | DFT, GFN2, g-xTB and force-field energies of single structures | |
| `explicit/mo` | Simulation of 20 ns, seed 701 | `5d308c4` |
| `explicit/mo-repeat` | Repeat of 30 ns, seed 702 | `25003e3` |
| `examples/calix` | Calixarene, first search, 10,000 evaluations | `853bcb8` |
| `examples/calix-2` | Second search, 10,000 evaluations | `fe3e560` |
| `examples/calix-3` | Longest search, 40,000 evaluations | `511925a` |
| `examples/calix-no-new-bonds-3` | Search with `--no-new-bonds`, 20,000 evaluations | `511925a` |
| `examples/calix-pool` | Common list of the conformers of these four searches | |
| `examples/cu-model` | DFT and GFN2 for the bond between copper and a methoxy group | |
| `explicit/calix-30` | Simulation of 30 ns. The first 5 ns are also in `explicit/calix` | `5d308c4`, then `9759154` |
| `parameters/mo`, `parameters/calix` | Topologies and how they were made | |
| `examples/mecbl-1` | Methylcobalamin, first search, 40,000 evaluations | `5c924f2` |
| `examples/mecbl-2` | Second search with another seed | `5c924f2` |
| `examples/mecbl-pool` | Common list of the conformers of both searches | |
| `examples/mecbl-adapt-1`, `examples/mecbl-adapt-2` | Both searches again with the step that was not adopted | not published |
| `development/adapt` | Code of this step as a patch for `89ad7a2`, rules and scripts of its test | |
| `examples/mecbl-dft` | GFN2 and DFT energies of single structures | |
| `explicit/mecbl-10` | Simulation of 10 ns, seed 701, and its analysis with the conformers of both searches | `5c924f2` |
| `explicit/mecbl-40` | Continued to 40 ns | `5c924f2` |
| `explicit/mecbl-600K` | Repeat of 10 ns with at most 600 K, seed 702 | `5c924f2` |
| `explicit/mecbl-water` | 5 ns more after 10 and after 40 ns, with the water molecules at the nucleotide loop | `5c924f2` |
| `explicit/mecbl-plain` | Ordinary simulations from the crystal structure | |
| `parameters/mecbl` | Crystal structure, topology and how it was made | `5c924f2`, equilibration `9145ce9` |
