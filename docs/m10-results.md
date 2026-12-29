# M10 results: a second comparison with CREST for metal complexes

**The goal is met.** For 16 transition-metal complexes that were not used in development, PyConSolv finds on average 1.65 times as many conformers within 3 kcal/mol as one default run of CREST 3.1.0 (95% interval 1.40 to 1.93). The lower limit had to reach 1.10. PyConSolv finds at least 97% of the known conformers of each complex, CREST between 0 and 100%. The search was allowed 40% of the energy evaluations of CREST. The conformers are minima of the semi-empirical method GFN2-xTB (GFN2) with the implicit solvent model ALPB for dichloromethane.

**A part of this lead comes from one step of CREST.** CREST removes structures whose bonds differ from those of the input. Around a metal, this also affects conformers with unchanged bonds. Without the conformers that this step removes, the ratio is 1.41 (1.17 to 1.71) for the 13 complexes that still have any. [This section](#the-bond-check-of-crest) explains both numbers. New runs of CREST without this step around the metal have not finished yet. Their result will be added here, whatever it is.

- **The result holds for GFN2 and not for density functional theory (DFT).** In ten complexes, PyConSolv finds a lower GFN2 conformer than CREST. DFT energies [do not confirm this](#the-lowest-conformers-with-dft). In four of the ten, the lowest conformer of CREST is the better one by 4 to 20 kcal/mol. In the other six, the two differ by less than 2 kcal/mol, which is within the uncertainty of this check. The energies are single points, and optimizations with DFT are running.
- **For two palladium complexes, KAJXUR and YESFOR, GFN2 gets the bonds at the metal wrong.** PyConSolv follows it and misses the conformers that DFT prefers, while CREST finds them. By the fixed rules, both complexes count in favour of PyConSolv. If they counted as failures, the ratio would be 1.39 (1.07 to 1.80), and the goal would be missed.
- **The first comparison stands.** For eight less flexible complexes, an earlier version of the search was [not better than CREST](m9-results.md) (1.02, 95% interval 0.66 to 1.57).
- **The computing time did not fall in the same way.** One evaluation takes about 2.5 times as much CPU time as in CREST ([Cost](#cost)).

The rules were fixed in the [protocol](m10-protocol.md) before the complexes were drawn. Two amendments were added while the programs ran, before any result was read. The first one adds the recount, the second one the control. The goal and its endpoint did not change.

## Coverage

| Complex | Metal | Atoms | Rotatable bonds | Conformers | CREST | PyConSolv | Ratio | Recount | Evaluations |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YESFOR | Pd | 65 | 9 | 1090 | 0% | 100% | 2.00 | – | 40% |
| HOXKEK | Pt | 57 | 8 | 455 | 83% | 99% | 1.20 | 1.19 | 40% |
| VAJNEC | Pt | 69 | 8 | 283 | 89% | 99% | 1.11 | 1.11 | 40% |
| TIYZAF | Cu | 50 | 9 | 126 | 13% | 98% | 2.00 | 2.00 | 40% |
| GERLEX | Zn | 61 | 7 | 124 | 15% | 100% | 2.00 | 1.44 | 40% |
| DOKTEF | Ni | 57 | 12 | 109 | 24% | 97% | 2.00 | 0.92 | 40% |
| GEJQAQ | Cd | 31 | 10 | 55 | 0% | 100% | 2.00 | 2.00 | 40% |
| LIBWOJ | Ag | 55 | 9 | 49 | 8% | 100% | 2.00 | 1.49 | 40% |
| MIKGEU | Zn | 63 | 8 | 44 | 5% | 100% | 2.00 | 2.00 | 40% |
| HOLTOR | Ni | 37 | 10 | 29 | 28% | 100% | 2.00 | 2.00 | 40% |
| DETHUI | Ni | 65 | 8 | 25 | 100% | 100% | 1.00 | 1.00 | 7% |
| KAJXUR | Pd | 41 | 8 | 22 | 0% | 100% | 2.00 | – | 16% |
| FOCSAS | Pt | 56 | 8 | 22 | 100% | 100% | 1.00 | 1.00 | 12% |
| HOLTUX | Zn | 37 | 10 | 17 | 6% | 100% | 2.00 | 2.00 | 40% |
| AGOBAA | Ag | 64 | 7 | 13 | 92% | 100% | 1.08 | 1.08 | 7% |
| RACYOM | Cd | 47 | 10 | 12 | 0% | 100% | 2.00 | – | 40% |

*Conformers are the estimated number of true minima within 3 kcal/mol that at least one of the two programs found. The next two columns give the share that each program found. Single ratios are limited to the range from 0.5 to 2. The recount is explained [below](#the-bond-check-of-crest), and a dash means that no conformer is left in it. The last column gives the evaluations of PyConSolv relative to CREST.*

PyConSolv is better for 13 complexes and about equal (within 10%) for three. It is worse for none. In 11 complexes, the ratio reaches its upper limit of 2.

| Conformers | CREST | PyConSolv | Difference in points |
| --- | ---: | ---: | ---: |
| Within 1 kcal/mol | 39.5% | 100.0% | +60.5 [+38.7, +81.2] |
| Within 2 kcal/mol | 37.0% | 99.6% | +62.7 [+42.1, +82.1] |
| Within 3 kcal/mol | 35.1% | 99.5% | +64.4 [+44.2, +83.0] |
| Within 3 kcal/mol, Boltzmann-weighted | 36.4% | 99.8% | +63.4 [+42.1, +83.4] |

In ten complexes, the lowest conformer of PyConSolv is lower than that of CREST, by 0.6 to 18 kcal/mol. In the other six, both programs find the same one. In five of the ten, this is also true if only the conformers count that the bond check of CREST keeps (by 0.6 to 2.7 kcal/mol). This comparison was not planned. [DFT](#the-lowest-conformers-with-dft) does not confirm most of these differences.

## The bond check of CREST

CREST compares the bonds of its structures with those of its input, and removes structures with any difference. This page calls the step the bond check. It derives the bonds from distances. For a bond to a metal, a change by 0.05 to 0.2 Å can decide whether it counts. CREST, therefore, also removes conformers that have all bonds of the input. In GERLEX, for example, it removes 98 of the 106 conformers that only PyConSolv found, because one bond between zinc and nitrogen is 2.30 Å long instead of 2.27 Å. Two more counts show how much of the result depends on this step.

**Recount.** The runs are the same, but conformers that only PyConSolv found and that the bond check removes count for neither program. These are 1476 of 1750. Of them, 985 have a new bond to the metal by the definition of PyConSolv, and 491 do not. The check would also remove 9 of the 771 conformers of CREST. For KAJXUR, YESFOR and RACYOM, no conformer is left. For the other 13 complexes, the ratio falls from 1.58 [1.30, 1.91] to 1.41 [1.17, 1.71]. PyConSolv is better for nine of them, about equal for four and worse for none.

**Control.** CREST runs again for the 16 complexes, with an option that leaves the metal and its donor atoms out of the bond check (`--notopo` with a list of these atoms). The [second amendment](m10-protocol.md#second-amendment-new-runs-of-crest-without-the-bond-check) explains why this setting was chosen. The searches of PyConSolv are not repeated. These runs have not finished yet. Their result will be added here, whatever it is.

## The lowest conformers with DFT

The comparison only judges how completely both programs find the minima of GFN2. For the ten complexes in which PyConSolv finds a lower conformer than CREST, DFT was used to check whether these conformers are really lower. The three lowest conformers of each program got a single-point energy with r²SCAN-3c and CPCM for dichloromethane, at their GFN2 geometries. This check was not planned.

| Complex | GFN2, lowest | DFT, lowest | DFT, best of three | Lowest conformer of PyConSolv, metal compared with the input |
| --- | ---: | ---: | ---: | --- |
| HOLTUX | −2.7 | −1.9 | −1.6 | same bonds |
| HOLTOR | −0.7 | −0.6 | +1.4 | same bonds |
| GERLEX | −0.6 | 0.0 | +1.6 | same bonds |
| TIYZAF | −0.6 | +0.9 | +0.9 | same bonds |
| LIBWOJ | −0.9 | +1.0 | +8.4 | two new Ag–O bonds, also in CREST |
| RACYOM | −4.4 | +1.7 | +1.7 | two new Cd–O bonds, also in CREST, and one Cd–N bond stretched |
| MIKGEU | −2.5 | +4.0 | +2.1 | other arrangement of the donors |
| GEJQAQ | −4.9 | +4.4 | +4.4 | other arrangement of the donors |
| YESFOR | −3.4 | +10.6 | +10.5 | Pd–N bond stretched from 2.31 to 2.62 Å |
| KAJXUR | −18.3 | +20.0 | +39.2 | two new Pd–C contacts, one of them in CREST |

*The first two columns of numbers compare the lowest GFN2 conformers of both programs, the third one the best of the three lowest GFN2 conformers of each. All values are the energy of PyConSolv minus that of CREST in kcal/mol, so negative ones are in favour of PyConSolv. Differences below about 3 kcal/mol are uncertain, because the geometries were not optimized with DFT. In a [test with GEJQAQ](#a-correction-after-the-comparison), the optimization changed the difference between two structures by 2.9 kcal/mol. Such optimizations are running now for the lowest conformers of both programs in all ten complexes. Their result will be added here. All complexes were treated as closed-shell singlets, as in the whole comparison. For nickel(II) with six donors, as in HOLTOR, this is not the ground state, and these calculations have no gap between occupied and empty orbitals. In the other nine complexes, the gap is 1.7 to 4.7 eV.*

- **KAJXUR** has two xanthate ligands, each bound to palladium through two sulfur atoms. In all 22 conformers that PyConSolv found, GFN2 has pulled the carbon atom between the two sulfur atoms of each ligand to palladium, from 2.72 Å in the input to between 2.1 and 2.2 Å. In the lowest one, a methyl group at the end of each ligand has come close as well (Pd–H 2.64 Å). GFN2 places these structures 30 kcal/mol below the ones without these contacts, and DFT places them 39 to 41 kcal/mol above the best one. The contact with carbon alone does not explain the low energy. With both chains cut after the first carbon atom, GFN2 places the pulled structure 5 kcal/mol above the normal one. Half of the difference comes from the methyl groups that reach palladium. The bond check of CREST removes such structures, and CREST found 93 conformers without the contact. PyConSolv found none of these. It should have noticed the contact. It names new bonds to the metal, but left out the neighbours of donor atoms, because they are always close. This has been [corrected](#a-correction-after-the-comparison) since.
- **YESFOR** is another palladium complex. In its lowest GFN2 conformer, a bond between palladium and nitrogen is stretched from 2.31 to 2.62 Å. Of the 1118 conformers that PyConSolv lists, 908 have a new bond to palladium, and in 188 a carbon atom next to a donor has come as close as in KAJXUR.
- **GEJQAQ and MIKGEU** contain cadmium and zinc with six donors. Around such metals, the rules count another arrangement of the donors as a conformer. All 55 conformers of GEJQAQ and 39 of the 44 of MIKGEU have such an arrangement, and CREST found none of them. The best structure of the DFT check has the arrangement of the input in both complexes.

**What this means.**

- For MIKGEU, GEJQAQ, YESFOR and KAJXUR, the lowest conformer of CREST is better in these single points, by 4 to 20 kcal/mol. For MIKGEU (4.0) and GEJQAQ (4.4), this is only a little more than the uncertainty. In no complex is that of PyConSolv better by more than 2 kcal/mol.
- For GEJQAQ, YESFOR and KAJXUR, the best structure of the check is not in the list of PyConSolv, and the three lowest ones of this list are 4 to 41 kcal/mol higher. With GFN2, the best structure is more than 3 kcal/mol above the lowest conformer of PyConSolv, which is the limit of its list. If these three complexes counted as failures, the ratio would be 1.27 [0.95, 1.70].
- The bond check of CREST does more than discard good conformers. In KAJXUR, YESFOR and GEJQAQ, it removes structures that are 4 to 41 kcal/mol above the best one with DFT. In HOLTUX and GERLEX, it also removes structures that are as good as most of those that it keeps.
- A more complete search of the GFN2 surface is, therefore, no advantage where GFN2 ranks the conformers wrongly. For metal complexes, the conformers of both programs are starting structures for DFT.

## A correction after the comparison

The program now counts a structure as another compound if an atom next to a donor has bound to the metal as well. This is the case if the two are closer than 1.1 times the sum of their covalent radii, the angle at the donor is below 80°, and the distance is at least 0.3 Å shorter than in the input. A ligand that becomes chelating is still a conformer, such as a triflate that binds through a second oxygen atom. Of the 10,650 conformers from all comparisons with complexes, the new rule rejects 23 of KAJXUR and 188 of YESFOR. The numbers on this page are those of the version before this change.

- **KAJXUR:** a new search with the same budget and seed ends at the lowest conformer of CREST. It finds 99% of the 239 known conformers within 3 kcal/mol, and CREST finds 40%. About half of its optimizations ended in the wrong structures and did not count. The program reports how many these are, and that they are 30 kcal/mol lower.
- **YESFOR:** the new rule does not help here, because the lowest conformer has a stretched bond and no such contact. A new search with `--no-new-bonds` found the same stretched conformers again. A limit for the length of the bond would have to be below 0.2 Å to exclude them, and good conformers of other complexes have bonds stretched by up to 0.18 Å. The program, therefore, only names bonds to a metal that are more than 0.25 Å longer than in the input. In YESFOR, 1082 of the 1118 conformers have such a bond, and the lowest one is among them. Of the lowest conformers of the 35 complexes in all comparisons, this is only the case for one more (RACYOM).

**The input as a check.** In four of the ten complexes of the DFT check (GERLEX, YESFOR, LIBWOJ and KAJXUR), the input structure has a clearly lower DFT energy than the three lowest conformers of PyConSolv, by 3.4 to 41 kcal/mol. In three more (GEJQAQ, RACYOM and TIYZAF), it is lower by 0.6 to 2.0 kcal/mol, which is within the uncertainty. For this comparison, the input was relaxed with GFN2 like all other structures, and the energies are single points. With `--dft 2` or more, the program also optimizes the input of a complex with DFT, and says so if it is the lowest structure. The search then ranks this complex wrongly. In a test with GEJQAQ, the optimization changed the order of the two. The input was 2.0 kcal/mol below the lowest conformer of PyConSolv in the single points, and 0.8 kcal/mol above it after the optimization. For this complex, the program, therefore, gave no such message.

## Another ranking of the conformers

The semi-empirical method g-xTB ranks the structures of the DFT check better than GFN2. It only works in vacuum, so the solvent contribution was taken from GFN2 (its energy with ALPB minus its energy in vacuum). All energies are single points at the GFN2 geometries. None of this was planned.

| Ten complexes of the DFT check, 68 structures with the inputs | GFN2 | g-xTB with the solvent contribution of GFN2 |
| --- | ---: | ---: |
| Error of the relative energies against DFT, median over the complexes | 3.8 kcal/mol | 1.7 kcal/mol |
| Error of the relative energies against DFT, mean over the complexes | 7.2 kcal/mol | 2.1 kcal/mol |
| Complexes in which the lowest structure is within 1 kcal/mol of the best one with DFT | 2 | 8 |

*The error of a complex is the root mean square over its structures.*

The error of GFN2 can be smaller for other complexes. These ten are those in which the two programs disagree about the lowest conformer, and most of the structures are the lowest ones of GFN2. KAJXUR contributes most to the mean.

For these complexes, the error of GFN2 is larger than the window of 3 kcal/mol in which the conformers were compared. The lowest conformer of a better method can, therefore, lie outside of this window. **The stored lists cannot show which program finds more of the conformers that are low with g-xTB.** The list of PyConSolv ends 3 kcal/mol above its lowest GFN2 conformer. The scored list of CREST ends 4 kcal/mol above the lowest one of CREST, and this is 3.9 to 32 kcal/mol above the lowest one of both programs. In these lists, PyConSolv has 0.86 times as many conformers as CREST within 3 kcal/mol of the lowest one with g-xTB (95% interval 0.66 to 1.12). Of the 310 conformers that only CREST has there, 308 are above the limit of the list of PyConSolv. Whether the search had seen them is not known, because its full records were not kept. A fair comparison needs new searches with a wider window, for example `--window 6`.

## Other endpoints

None of these has a claim of its own.

| Endpoint | Ratio | Complexes |
| --- | ---: | ---: |
| **Primary endpoint** | **1.65 [1.40, 1.93]** | 16 |
| Recount | 1.41 [1.17, 1.71] | 13 |
| Control | not finished | |
| Lower one of the ratios of the comparison and the control | not finished | |
| Without conformers that have a new bond to the metal | 1.59 [1.33, 1.92] | 14 |
| KAJXUR as a failure (not planned) | 1.51 [1.21, 1.89] | 16 |
| KAJXUR and YESFOR as failures (not planned) | 1.39 [1.07, 1.80] | 16 |
| Without the complexes that need the fix of CREST | 1.51 [1.21, 1.88] | 11 |
| After a quarter of the evaluations | 1.64 [1.40, 1.93] | 16 |
| With the other compounds of CREST counted as missed | 1.63 [1.38, 1.93] | 16 |

All conformers of RACYOM and LIBWOJ have a new bond to the metal. The published CREST runs into its memory error for DOKTEF, GEJQAQ, HOLTOR, MIKGEU and RACYOM. The mean without the limits of 0.5 and 2 cannot be given, because CREST finds no conformer of four complexes.

Three complexes are similar. HOLTOR and HOLTUX have the same ligands and differ in the metal, and GEJQAQ also has four water molecules and two squarate ligands. If the three counted as one, the ratio would be 1.60 [1.34, 1.92], and that of the recount 1.33 [1.09, 1.62]. The recount would then miss the limit of 1.10. This was not planned either.

## Cost

PyConSolv used 28% of the evaluations of CREST (geometric mean), and 32% all together. In four complexes, the search stopped before the end of its budget, because it had found nothing new for a long time.

The CPU times can only be compared for eight of the 16 complexes, because the processor ran at 40% of its base clock from 01:37 to about 10:10 on 28 December. For these eight, PyConSolv needed 48% of the CPU time of CREST all together (21.2 of 43.9 hours) and 22% of its evaluations. For the five of them in which the search used its whole budget, it needed about the same CPU time as CREST (99 to 120%). On average, one evaluation cost PyConSolv 2.5 times as much CPU time as CREST.

A part of the CPU time of the search comes from a slow library. The `tblite` package from PyPI contains the reference version of BLAS and LAPACK, and the one from conda-forge uses OpenBLAS. For the development complex IWEWAJ (63 atoms), one evaluation during an optimization takes 135 ms with the first package and 75 ms with the second one. CREST needs 85 to 90 ms for the same structures. In a whole search of this complex with 3,000 evaluations, the package from conda-forge lowers the CPU time per evaluation by 30%. For a molecule with 24 atoms, it changes nothing. The comparison used the slow library, because its rules had fixed the environment.

## What happened during the comparison

- **Panel.** The rule looked at 786 complexes and took 16 and six reserves. The SHA-256 sum of `panel.json` is `6e552a680e536ef4e4227fe82236756840776e0ff266693372a5236913298f8f`. No reserve was needed. All runs of CREST and all searches succeeded at the first attempt.
- **Slow processor.** During part of the comparison, the processor was slow (see [Cost](#cost)). The conformers and the counted evaluations do not depend on this.
- **Interruption.** On 28 December at 18:55, the computer went to sleep, and a safeguard ended all runs. Until then, all runs of CREST and 15 searches had finished. The last search (YESFOR) went on from its stored records on the next morning, with the same code and settings. In a test with a development complex, a search that was interrupted in this way gave exactly the same result as one that was not. The CPU time of the search of YESFOR is, therefore, not known.
- **Order of the scoring.** The 15 finished complexes were scored while this search was still running. Nothing was read before all 16 were scored.

## The trial with development complexes

Before and during the comparison, both programs also ran for eleven complexes from the file that was used to develop the search. They do not count for the goal.

| Complex | Metal | Atoms | Rotatable bonds | Conformers | CREST | PyConSolv | Ratio | Recount | Evaluations | CPU time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GEMCIM | Cd | 69 | 12 | 3848 | 52% | 94% | 1.81 | 1.81 | 40% | 99% |
| OKOJOQ | Cd | 55 | 8 | 246 | 12% | 100% | 2.00 | 2.00 | 40% | 115% |
| ANOBUD | Ni | 57 | 9 | 89 | 60% | 100% | 1.68 | 1.25 | 40% | 92% |
| ZICTEO | Au | 64 | 8 | 74 | 66% | 96% | 1.45 | 1.32 | 40% | 119% |
| ROYKOI | Ag | 54 | 9 | 34 | 44% | 94% | 2.00 | 0.93 | 22% | 46% |
| IJEDUX | Zn | 47 | 7 | 30 | 40% | 100% | 2.00 | 1.25 | 40% | 87% |
| GEKGOU | Ni | 67 | 8 | 23 | 39% | 100% | 2.00 | 1.10 | 40% | 98% |
| UVOXEJ | Pd | 49 | 8 | 16 | 81% | 100% | 1.23 | 1.23 | 7% | 15% |
| IWEWAJ | Zn | 63 | 8 | 12 | 0% | 100% | 2.00 | – | 40% | 110% |
| LULKAH | Ni | 70 | 8 | 5 | 100% | 100% | 1.00 | 1.00 | 5% | 8% |

*IWEWAJ has no conformer left in the recount. CREST was the fixed program for IJEDUX, GEKGOU and IWEWAJ and the published one for the others.*

The ratio over these ten complexes is 1.67 [1.40, 2.00]. For the nine complexes of the recount, it is 1.64 [1.35, 1.99] with all conformers and 1.28 [1.06, 1.56] in the recount. CREST failed twice for the eleventh complex, LUPTEV. A later run ended normally, but found none of its eleven conformers. All of these have new bonds between zinc and nitrogen, so the recount leaves this complex out as well.

Second runs of CREST for two complexes show how much its result changes from run to run. For UVOXEJ, the ratio is 1.07 instead of 1.23. For IJEDUX, it is 1.58 instead of 2.00.

The second amendment gives the [trial of the control](m10-protocol.md#second-amendment-new-runs-of-crest-without-the-bond-check) with four of these complexes.

## Limits

- Both programs look for minima of GFN2. How good these minima are is another question, as KAJXUR and the DFT energies above show. For the [molybdenum catalyst](m9-results.md#molybdenum-catalyst-for-olefin-metathesis), GFN2 is wrong by 8 to 18 kcal/mol.
- The result holds for closed-shell complexes of nickel, palladium, platinum, copper, silver, zinc and cadmium with 31 to 69 atoms and 7 to 12 rotatable bonds, and for one run of each program. The rule also allowed gold and mercury, but none of these complexes was drawn. The primary endpoint compares with the default settings of CREST.
- CREST was not the published program, but a build with a fix for a [memory error](m10-protocol.md#a-memory-error-in-crest-310), which makes the published one crash for some complexes.
- For metals that exchange their ligands quickly (zinc, cadmium, silver and copper with four or six donors), the rules count another arrangement of the ligands as a conformer.

The values for each complex are in [m10-coverage.csv](m10-coverage.csv).
