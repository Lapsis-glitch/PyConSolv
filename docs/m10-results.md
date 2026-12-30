# M10 results: a second comparison with CREST for metal complexes

**The goal is met.** For 16 transition-metal complexes that were not used in development, PyConSolv finds on average 1.65 times as many conformers within 3 kcal/mol as one default run of CREST 3.1.0 (95% interval 1.40 to 1.93). The lower limit had to reach 1.10. PyConSolv finds at least 97% of the known conformers of each complex, CREST between 0 and 100%. The search was allowed 40% of the energy evaluations of CREST. The conformers are minima of the semi-empirical method GFN2-xTB (GFN2) with the implicit solvent model ALPB for dichloromethane.

**A part of this lead comes from one step of CREST.** CREST removes structures whose bonds differ from those of the input. Around a metal, this also affects conformers with unchanged bonds. Two more counts leave this step out, and [this section](#the-bond-check-of-crest) explains them. Without the conformers that it removes, the ratio is 1.41 (95% interval 1.17 to 1.71) for the 13 complexes that still have any. Against new runs of CREST without this step around the metal, it is 1.43 (1.23 to 1.67) for all 16. One of these runs was faulty. With a repeat of this run, the ratio is 1.38 (1.19 to 1.60).

- **PyConSolv finds more conformers, but rarely a lower one.** In ten complexes, its lowest conformer is lower than that of the default run of CREST. This is mostly due to the same step. In the new runs, with the faulty one repeated, both programs find the same lowest conformer in 14 of the 16 complexes, and in the other two, that of PyConSolv is lower by 0.6 and 0.7 kcal/mol.
- **The result holds for minima of GFN2.** With density functional theory (DFT), the conformers of PyConSolv that GFN2 ranks lowest are not better than those of CREST. In [nine complexes](#the-lowest-conformers-with-dft), one or two of the lowest conformers of each program were optimized with DFT. The lowest one of PyConSolv then ends lower than that of CREST in five complexes and higher in four, by at most 2.2 kcal/mol. If the better one of the optimized conformers of each program counts, PyConSolv is lower in three, CREST in five, by at most 3.4 kcal/mol, and both are equal in one. In five complexes, the input ends lower than the optimized conformers of PyConSolv, and in three of them also lower than those of CREST. An earlier version of this page said that DFT clearly prefers the lowest conformer of CREST in four complexes. That was based on single-point energies and is withdrawn.
- **For two palladium complexes, KAJXUR and YESFOR, GFN2 gets the bonds at the metal wrong.** Nearly all conformers that PyConSolv lists for them have such a wrong bond. CREST avoids this with its bond check and finds conformers with the right bonds. By the fixed rules, both complexes count in favour of PyConSolv. If they counted as failures, the ratio would be 1.39 (1.07 to 1.80), and the goal would be missed.
- **The first comparison stands.** For eight less flexible complexes, an earlier version of the search was [not better than CREST](m9-results.md) (1.02, 95% interval 0.66 to 1.57).
- **The computing time did not fall in the same way.** One evaluation takes about 2.5 times as much CPU time as in CREST ([Cost](#cost)).

The rules were fixed in the [protocol](m10-protocol.md) before the complexes were drawn. Two amendments were added while the programs ran, before any result was read. The first one adds the recount, the second one the control. The goal and its endpoint did not change.

## Coverage

| Complex | Metal | Atoms | Rotatable bonds | Conformers | CREST | PyConSolv | Ratio | Recount | Control | Evaluations |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YESFOR | Pd | 65 | 9 | 1090 | 0% | 100% | 2.00 | – | 1.38 | 40% |
| HOXKEK | Pt | 57 | 8 | 455 | 83% | 99% | 1.20 | 1.19 | 1.20 | 40% |
| VAJNEC | Pt | 69 | 8 | 283 | 89% | 99% | 1.11 | 1.11 | 1.16 | 40% |
| TIYZAF | Cu | 50 | 9 | 126 | 13% | 98% | 2.00 | 2.00 | 2.00 | 40% |
| GERLEX | Zn | 61 | 7 | 124 | 15% | 100% | 2.00 | 1.44 | 2.00 (1.08) | 40% |
| DOKTEF | Ni | 57 | 12 | 109 | 24% | 97% | 2.00 | 0.92 | 2.00 | 40% |
| GEJQAQ | Cd | 31 | 10 | 55 | 0% | 100% | 2.00 | 2.00 | 2.00 | 40% |
| LIBWOJ | Ag | 55 | 9 | 49 | 8% | 100% | 2.00 | 1.49 | 1.18 | 40% |
| MIKGEU | Zn | 63 | 8 | 44 | 5% | 100% | 2.00 | 2.00 | 1.33 | 40% |
| HOLTOR | Ni | 37 | 10 | 29 | 28% | 100% | 2.00 | 2.00 | 2.00 | 40% |
| DETHUI | Ni | 65 | 8 | 25 | 100% | 100% | 1.00 | 1.00 | 1.00 | 7% |
| KAJXUR | Pd | 41 | 8 | 22 | 0% | 100% | 2.00 | – | 1.00 | 16% |
| FOCSAS | Pt | 56 | 8 | 22 | 100% | 100% | 1.00 | 1.00 | 1.00 | 12% |
| HOLTUX | Zn | 37 | 10 | 17 | 6% | 100% | 2.00 | 2.00 | 2.00 | 40% |
| AGOBAA | Ag | 64 | 7 | 13 | 92% | 100% | 1.08 | 1.08 | 1.08 | 7% |
| RACYOM | Cd | 47 | 10 | 12 | 0% | 100% | 2.00 | – | 1.50 | 40% |

*Conformers are the estimated number of true minima within 3 kcal/mol that at least one of the two programs found. The next two columns give the share that each program found. Single ratios are limited to the range from 0.5 to 2. The recount and the control are explained [below](#the-bond-check-of-crest), and a dash means that no conformer is left in the recount. For GERLEX, the control run of CREST was faulty, and the number in parentheses comes from its repeat. The last column gives the evaluations of PyConSolv relative to CREST.*

PyConSolv is better for 13 complexes and about equal (within 10%) for three. It is worse for none. In 11 complexes, the ratio reaches its upper limit of 2.

| Conformers | CREST | PyConSolv | Difference in points |
| --- | ---: | ---: | ---: |
| Within 1 kcal/mol | 39.5% | 100.0% | +60.5 [+38.7, +81.2] |
| Within 2 kcal/mol | 37.0% | 99.6% | +62.7 [+42.1, +82.1] |
| Within 3 kcal/mol | 35.1% | 99.5% | +64.4 [+44.2, +83.0] |
| Within 3 kcal/mol, Boltzmann-weighted | 36.4% | 99.8% | +63.4 [+42.1, +83.4] |

In ten complexes, the lowest conformer of PyConSolv is lower than that of CREST, by 0.6 to 18 kcal/mol. In the other six, both programs find the same one. In five of the ten, this is also true if only the conformers count that the bond check of CREST keeps (by 0.6 to 2.7 kcal/mol). In the control, it is only true for HOLTOR, GERLEX and TIYZAF (by 0.6 to 0.8 kcal/mol), and with the repeated run of GERLEX only for HOLTOR and TIYZAF. This comparison was not planned.

## The bond check of CREST

CREST compares the bonds of its structures with those of its input, and removes structures with any difference. This page calls the step the bond check. It derives the bonds from distances. For a bond to a metal, a change by 0.05 to 0.2 Å can decide whether it counts. CREST, therefore, also removes conformers that have all bonds of the input. In GERLEX, for example, it removes 98 of the 106 conformers that only PyConSolv found, because one bond between zinc and nitrogen is 2.30 Å long instead of 2.27 Å. Two more counts show how much of the result depends on this step.

**Recount.** The runs are the same, but conformers that only PyConSolv found and that the bond check removes count for neither program. These are 1476 of 1750. Of them, 985 have a new bond to the metal by the definition of PyConSolv, and 491 do not. The check would also remove 9 of the 771 conformers of CREST. For KAJXUR, YESFOR and RACYOM, no conformer is left. For the other 13 complexes, the ratio falls from 1.58 [1.30, 1.91] to 1.41 [1.17, 1.71]. PyConSolv is better for nine of them, about equal for four and worse for none.

**Control.** CREST ran again for the 16 complexes, with an option that leaves the metal and its donor atoms out of the bond check (`--notopo` with a list of these atoms). The [second amendment](m10-protocol.md#second-amendment-new-runs-of-crest-without-the-bond-check) explains why this setting was chosen. The searches of PyConSolv were not repeated. Their conformers count if they were found within 40% of the evaluations of the new run and within the old budget. CREST now finds 63% of the conformers on average, instead of 35%, and PyConSolv finds 96%. The ratio is 1.43 [1.23, 1.67]. PyConSolv is better for 12 complexes, about equal for four and worse for none. With the lower one of the two ratios of each complex, that of the comparison and that of the control, the mean is 1.43 [1.22, 1.67]. The new runs needed about as many evaluations as the old ones (1.01 times all together).

The control also shows what the bond check is good for. In KAJXUR and YESFOR, the default runs of CREST found 93 and 644 conformers with the right bonds. Without the check, CREST ends in the same wrong structures as PyConSolv. All of its 34 conformers of KAJXUR and 922 of its 935 of YESFOR have wrong bonds at palladium.

**One run of the control was faulty.** In GERLEX, all 42 metadynamics simulations of CREST broke off, and the run ended after 5% of the evaluations of the first one. The option is not the cause, because CREST only uses it when it sorts its structures. The cause is the time step. CREST tests it with a simulation of 1 ps that starts with random velocities. In the first run, this test failed with 5 and 4 fs, so CREST used 3 fs. All 28 metadynamics simulations then finished, and five of the eight shorter simulations that follow broke off. In the control, the test passed with 4 fs, but none of the 42 metadynamics simulations finished. By the fixed rules, the run counts, because CREST ended without an error. Without GERLEX, the ratio of the control is 1.40 [1.20, 1.64].

After the control had been read, this run was repeated once with a fixed time step of 3 fs (`-tstep 3`). All 28 metadynamics simulations finished, and two of the eight shorter ones broke off. CREST now finds 91% of the conformers of GERLEX and PyConSolv 98%, and both find the same lowest one. The ratio of GERLEX falls from 2.00 to 1.08. In the comparison, where the bond check was on, CREST had found 15% of the conformers. These are single runs, and the result of CREST [changes from run to run](#the-trial-with-development-complexes). The repeated run needed 1.5 times as many evaluations as the first one. The numbers of the control change as follows.

| Control | With the faulty run, by the fixed rules | With the repeated run, not planned |
| --- | ---: | ---: |
| **Ratio** | **1.43 [1.23, 1.67]** | **1.38 [1.19, 1.60]** |
| Lower one of the ratios of the comparison and the control | 1.43 [1.22, 1.67] | 1.37 [1.18, 1.60] |
| With the other compounds of CREST counted as missed | 1.31 [1.11, 1.55] | 1.26 [1.08, 1.48] |
| Without conformers that have a new bond to the metal (14 complexes) | 1.44 [1.20, 1.73] | 1.38 [1.16, 1.65] |
| With the three [similar complexes](#other-endpoints) counted as one | 1.37 [1.16, 1.60] | 1.31 [1.12, 1.52] |
| Complexes in which PyConSolv is better, about equal, worse | 12, 4, 0 | 11, 5, 0 |
| Share of the conformers that CREST finds, mean | 63% | 68% |
| Share of the conformers that PyConSolv finds, mean | 96% | 97% |

With the repeated run, the lower limit stays above 1.10 in all of these counts but one. If the other compounds of CREST count as missed, it is 1.08.

## The lowest conformers with DFT

The comparison only judges how completely both programs find the minima of GFN2. For the ten complexes in which PyConSolv finds a lower conformer than the default run of CREST, DFT was used to check whether these conformers are really lower. This check was not planned. It uses r²SCAN-3c with CPCM for dichloromethane. First, the three lowest conformers of each program got a single-point energy at their GFN2 geometries. Then, the lowest conformer of each program was optimized. If the single points preferred another one of the three, that one was optimized as well. The input was optimized too.

**Neither program is clearly ahead.** Nine of the ten complexes can be judged. After the optimization, the lowest conformer of PyConSolv is lower in five of them, by 0.1 to 1.0 kcal/mol, and that of CREST in four, by 0.2 to 2.2 kcal/mol. The mean difference is +0.2 kcal/mol [−0.6, +1.0]. If the better one of the one or two optimized conformers of each program counts, PyConSolv is lower in three complexes, by 0.4 to 1.0 kcal/mol, CREST in five, by 0.2 to 3.4 kcal/mol, and both are equal in one. The mean difference is then +0.5 kcal/mol [−0.5, +1.6]. The tenth complex, HOLTOR, contains nickel(II) with six donors. The calculations treat it as a closed-shell singlet, which is [the wrong state](#limits). In this state, DFT opens two of the Ni–O bonds from 2.39 to about 3.4 Å.

**The order of GFN2 decides which conformers were compared.** Only one or two of the three lowest conformers of each program were optimized. In five of the nine complexes (HOLTUX, GERLEX, TIYZAF, LIBWOJ and MIKGEU), PyConSolv also found the lowest conformer of CREST, but GFN2 puts it at places 4 to 19 of the list. The conformer that ends lowest in LIBWOJ is the second one of CREST. In the list of PyConSolv, it is at place 24 of 52. In RACYOM, GEJQAQ, YESFOR and KAJXUR, the lowest conformer of CREST is more than 3 kcal/mol above that of PyConSolv, and is, therefore, outside the list of PyConSolv. The list of CREST does not contain the lowest conformer of PyConSolv in any of the nine, because the complexes were chosen in this way.

**The single points were misleading.** An earlier version of this page concluded from them that the lowest conformer of CREST is clearly better in four of the ten complexes, by 4 to 20 kcal/mol. The optimizations confirm this only for MIKGEU, by 2.2 kcal/mol. The difference falls from 20.0 to −0.1 kcal/mol for KAJXUR, from 10.6 to +0.2 kcal/mol for YESFOR and from 4.4 to −1.0 kcal/mol for GEJQAQ. The single points still helped to choose the conformers. In nine cases, they preferred the second or third one, and this one ended up to 3.2 kcal/mol lower than the first one of the same program, and at most 0.2 kcal/mol higher.

**The input should be optimized as well.** The inputs are structures from the Cambridge Structural Database after an optimization with GFN2. With DFT, the input ends lower than the optimized conformers of both programs in TIYZAF (by 2.3 kcal/mol), GERLEX (by 1.8 kcal/mol) and KAJXUR (by 1.3 kcal/mol). In LIBWOJ (by 0.8 kcal/mol) and RACYOM (by 0.2 kcal/mol), it ends lower than those of PyConSolv, but not than those of CREST. GFN2 does not show this. It places the inputs 1.5 to 32 kcal/mol above the lowest conformer of PyConSolv. The list of PyConSolv ends at 3 kcal/mol, and contains only the input of GERLEX (place 30 of 128). The list of CREST ends at 6 kcal/mol, and contains the inputs of GERLEX, MIKGEU, GEJQAQ and YESFOR. That of KAJXUR is among the structures that CREST filed as rotamers.

| Complex | GFN2, lowest | DFT single points, lowest | DFT single points, best of three | DFT optimized, lowest | DFT optimized, best | Input, DFT optimized | Lowest GFN2 conformer of PyConSolv, metal compared with the input |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| HOLTUX | −2.7 | −1.9 | −1.6 | −0.7 | −0.6 | +1.8 | same bonds |
| GERLEX | −0.6 | 0.0 | +1.6 | −0.3 | +0.8 | −1.8 | same bonds |
| TIYZAF | −0.6 | +0.9 | +0.9 | −0.4 | −0.4 | −2.3 | same bonds |
| LIBWOJ | −0.9 | +1.0 | +8.4 | +0.8 | +3.4 | +2.6 | two new Ag–O bonds, also in CREST |
| RACYOM | −4.4 | +1.7 | +1.7 | +1.3 | +1.3 | +1.1 | two new Cd–O bonds, also in CREST, and one Cd–N bond stretched |
| MIKGEU | −2.5 | +4.0 | +2.1 | +2.2 | +1.0 | +3.4 | other arrangement of the donors |
| GEJQAQ | −4.9 | +4.4 | +4.4 | −1.0 | −1.0 | +0.3 | other arrangement of the donors |
| YESFOR | −3.4 | +10.6 | +10.5 | +0.2 | +0.2 | +0.3 | Pd–N bond stretched from 2.31 to 2.62 Å |
| KAJXUR | −18.3 | +20.0 | +39.2 | −0.1 | 0.0 | −1.3 | two new Pd–C contacts, one of them in CREST |
| HOLTOR | −0.7 | −0.6 | +1.4 | – | – | – | same bonds, but [wrong electronic state](#limits) |

*All values are in kcal/mol. All columns but the one of the input give the energy of PyConSolv minus that of CREST, so negative values are in favour of PyConSolv. The columns with "lowest" compare the lowest GFN2 conformers of both programs. "Best of three" compares the best single point of each, and "best" the better one of the one or two optimized conformers of each. The column of the input gives its energy relative to the lowest optimized conformer of both programs. The optimizations have no frequency calculation. All complexes were treated as closed-shell singlets, as in the whole comparison. Except in HOLTOR, the gap between occupied and empty orbitals is 1.7 to 5.2 eV. The energies of all structures are in [m10-dft.csv](m10-dft.csv), relative to the lowest GFN2 conformer of PyConSolv. This table also gives their places in the lists that the two programs wrote, and the same letter to structures that end in the same conformer.*

*In nine of the 38 optimizations, ORCA took a step that raised the energy by more than 5 kcal/mol (7.5 to 31.7), because the step in internal coordinates failed. In four of them, the structure still changed to another conformer afterwards. These four were, therefore, repeated from the geometry before this step, with a smaller step size. All ended in the same conformer as before, with the same energy within 0.01 kcal/mol. One optimization of LIBWOJ was started again from its last geometry, because its energy went up and down after such a step.*

- **KAJXUR** has two xanthate ligands, each bound to palladium through two sulfur atoms. In all 22 conformers that PyConSolv found, GFN2 has pulled the carbon atom between the two sulfur atoms of each ligand to palladium, from 2.72 Å in the input to between 2.1 and 2.2 Å. In the lowest one, a methyl group at the end of each ligand has come close as well (Pd–H 2.64 Å). GFN2 places these structures 30 kcal/mol below the ones without these contacts. DFT does not keep them. In the optimizations, the contacts with carbon open again, also the one in the lowest conformer of CREST. This one had only formed in the new optimization for the scoring, and the list that CREST wrote has no such contact. All four optimized conformers of both programs end within 0.1 kcal/mol of each other, and the input ends 1.3 kcal/mol lower. The contact with carbon alone does not explain the low energy with GFN2. With both chains cut after the first carbon atom, GFN2 places the pulled structure 5 kcal/mol above the normal one. Half of the difference comes from the methyl groups that reach palladium. The bond check of CREST removes such structures, and CREST found 93 conformers without the contact. PyConSolv found none of these. It should have noticed the contact. It names new bonds to the metal, but left out the neighbours of donor atoms, because they are always close. This has been [corrected](#a-correction-after-the-comparison) since.
- **YESFOR** is another palladium complex. In its lowest GFN2 conformer, a bond between palladium and nitrogen is stretched from 2.31 to 2.62 Å. DFT does not keep this. After the optimization, the bond is 2.18 Å long, as in the lowest conformer of CREST. The two are different conformers, and their energies differ by only 0.2 kcal/mol. Of the 1118 conformers of PyConSolv in the scoring, 908 have a new bond to palladium, and in 188 a carbon atom next to a donor has come as close as in KAJXUR.
- **GEJQAQ and MIKGEU** contain cadmium and zinc with six donors. Around such metals, the rules count another arrangement of the donors as a conformer. All 55 conformers of GEJQAQ and 39 of the 44 of MIKGEU have such an arrangement, and CREST found none of them. DFT keeps the other arrangement in both. After the optimization, it is 1.0 kcal/mol below the lowest conformer of CREST in GEJQAQ, and 2.2 kcal/mol above it in MIKGEU.
- **RACYOM and LIBWOJ** contain cadmium and silver. In the lowest GFN2 conformers of both programs, two oxygen atoms that are free in the input have bound to the metal. DFT keeps these bonds in RACYOM (Cd–O 2.43 to 2.51 Å). The input does not have them, and ends only 1.1 kcal/mol above the lowest conformer of CREST, whereas GFN2 places it 7.9 kcal/mol higher. In LIBWOJ, DFT opens the new bonds again. Silver is then bound to its two nitrogen atoms only, as in the input (Ag–N 2.08 Å). The second conformer of CREST ends lowest there, 3.4 kcal/mol below the better one of PyConSolv.

**What this means.**

- DFT energies at GFN2 geometries are not enough to rank the conformers of a metal complex. The conformers must be optimized with DFT first. In KAJXUR, the heavy atoms move by more than 2 Å (root mean square deviation), because the wrong contacts open.
- A lower GFN2 energy is no sign of a better structure in these complexes. The lowest conformer of PyConSolv is lower in all ten with GFN2, but only in five of nine with DFT. In three of the nine, the input ends lower than the optimized conformers of both programs. A few of the lowest GFN2 conformers are, therefore, not enough for DFT. In LIBWOJ, the best one is only at place 24 of the list of PyConSolv.
- The bond check of CREST removes good and bad structures. In KAJXUR, it removes structures with wrong bonds. In GEJQAQ, it removes conformers that are as good with DFT as those that it keeps.
- A more complete search of the GFN2 surface is no advantage where GFN2 gets the bonds wrong. For metal complexes, the conformers of both programs are starting structures for DFT, and the input should be one of them as well.

## A correction after the comparison

The program now counts a structure as another compound if an atom next to a donor has bound to the metal as well. This is the case if the two are closer than 1.1 times the sum of their covalent radii, the angle at the donor is below 80°, and the distance is at least 0.3 Å shorter than in the input. A ligand that becomes chelating is still a conformer, such as a triflate that binds through a second oxygen atom. Of the 10,650 conformers from all comparisons with complexes, the new rule rejects 23 of KAJXUR and 188 of YESFOR. The numbers on this page are those of the version before this change.

- **KAJXUR:** a new search with the same budget and seed ends at the lowest conformer of CREST. It finds 99% of the 239 known conformers within 3 kcal/mol, and CREST finds 40%. About half of its optimizations ended in the wrong structures and did not count. The program reports how many these are, and that they are 30 kcal/mol lower.
- **YESFOR:** the new rule does not help here, because the lowest conformer has a stretched bond and no such contact. A new search with `--no-new-bonds` found the same stretched conformers again. A limit for the length of the bond would have to be below 0.2 Å to exclude them, and good conformers of other complexes have bonds stretched by up to 0.18 Å. The program, therefore, only names bonds to a metal that are more than 0.25 Å longer than in the input. In YESFOR, 1082 of the 1118 conformers have such a bond, and the lowest one is among them. Of the lowest conformers of the 35 complexes in all comparisons, this is only the case for one more (RACYOM).

**The input as a check.** With `--dft 2` or more, the program now also optimizes the input of a complex with DFT, and says so if it is lower than the optimized conformers of the search. In the optimizations [above](#the-lowest-conformers-with-dft), this is the case for five of the nine complexes.

## Equivalent arms

After the comparison, a test of `--dft 2` with YESFOR showed two errors of the program. The ligand of YESFOR has two equivalent CH₂N(CH₃)₂ arms, and one of them is bound to palladium in the input. In the lowest GFN2 conformer, both arms are close to the metal (Pd–N 2.61 and 2.71 Å). In the optimization with DFT, the free arm took the place of the bound one. This is still the same compound, but the program dropped the structure, because the bond of the input was gone. It then reported that the input is lower than all structures from the search, although none of them was left. The dropped structure is 0.1 kcal/mol lower than the input.

Both errors are corrected. The DFT stage now recognizes arms that have changed places, and optimizes each conformer only once. It names every structure that it drops, and compares the input with the search only if a conformer from the search is left.

The search itself has the same gap at metals with a fixed arrangement of the donors. If both arms are close to such a metal, it can list the conformer twice. Of the 1120 entries in its list for YESFOR (1118 after the new optimization in the scoring), 630 are different conformers. The other 23 complexes of the two comparisons have no such pairs. The search can also drop a structure in which the arms have changed places. In 418 stored searches of 322 complexes, this happened to five structures of three complexes. In the scoring, no structure of CREST was dropped for this reason. If each conformer of YESFOR counts once, the results hardly change:

| Ratio | As above | Each conformer counted once |
| --- | ---: | ---: |
| **Comparison** | **1.65 [1.40, 1.93]** | **1.65 [1.40, 1.93]** |
| Control | 1.43 [1.23, 1.67] | 1.42 [1.22, 1.66] |
| Control with the repeated run of GERLEX | 1.38 [1.19, 1.60] | 1.37 [1.18, 1.59] |
| Control with the repeated run and the other compounds of CREST counted as missed | 1.26 [1.08, 1.48] | 1.25 [1.07, 1.47] |

## Another ranking of the conformers

At the GFN2 geometries, the semi-empirical method g-xTB reproduces the DFT energies better than GFN2. g-xTB only works in vacuum, so the solvent contribution was taken from GFN2 (its energy with ALPB minus its energy in vacuum). All energies are single points at the GFN2 geometries. None of this was planned.

| Ten complexes of the DFT check, 68 structures with the inputs | GFN2 | g-xTB with the solvent contribution of GFN2 |
| --- | ---: | ---: |
| Error of the relative energies against DFT, median over the complexes | 3.8 kcal/mol | 1.7 kcal/mol |
| Error of the relative energies against DFT, mean over the complexes | 7.2 kcal/mol | 2.1 kcal/mol |
| Complexes in which the lowest structure is within 1 kcal/mol of the best one in the DFT single points | 2 | 8 |

*The error of a complex is the root mean square over its structures.*

The order can change in an optimization with DFT. The second table, therefore, compares the same single points with the energies after this optimization.

| Nine complexes, 36 optimized structures | GFN2 | g-xTB with the solvent contribution of GFN2 | DFT single points |
| --- | ---: | ---: | ---: |
| Error of the relative energies, median over the complexes | 2.7 kcal/mol | 2.1 kcal/mol | 1.3 kcal/mol |
| Error of the relative energies, mean over the complexes | 4.5 kcal/mol | 3.4 kcal/mol | 3.8 kcal/mol |
| Complexes in which the lowest structure is within 1 kcal/mol of the best one after the optimization | 3 | 7 | 6 |
| Energy of this structure above the best one after the optimization, at most | 4.0 kcal/mol | 1.1 kcal/mol | 2.8 kcal/mol |

*Each complex has three to five structures. Up to two of them were chosen by their DFT single points, which is an advantage for the last column.*

The error of GFN2 can be smaller for other complexes. These ten are those in which the two programs disagree about the lowest conformer, and most of the structures are the lowest ones of GFN2. KAJXUR contributes most to the mean.

For these complexes, the error of GFN2 is larger than the window of 3 kcal/mol in which the conformers were compared. The lowest conformer of a better method can, therefore, lie outside of this window. **The stored lists cannot show which program finds more of the conformers that are low with g-xTB.** The list of PyConSolv ends 3 kcal/mol above its lowest GFN2 conformer. The scored list of CREST ends 4 kcal/mol above the lowest one of CREST, and this is 3.9 to 32 kcal/mol above the lowest one of both programs. In these lists, PyConSolv has 0.86 times as many conformers as CREST within 3 kcal/mol of the lowest one with g-xTB (95% interval 0.66 to 1.12). Of the 310 conformers there that PyConSolv does not list, 308 are above the limit of its list. Whether the search had seen them is only known for YESFOR, because the full records of the other searches were not kept. It had found at least 54 of the 84 conformers of YESFOR, but did not list them because of the limit. A fair comparison needs new searches with a wider window, for example `--window 6`.

## Other endpoints

None of these has a claim of its own.

| Endpoint | Ratio | Complexes |
| --- | ---: | ---: |
| **Primary endpoint** | **1.65 [1.40, 1.93]** | 16 |
| Recount | 1.41 [1.17, 1.71] | 13 |
| Control | 1.43 [1.23, 1.67] | 16 |
| Lower one of the ratios of the comparison and the control | 1.43 [1.22, 1.67] | 16 |
| Control without GERLEX, whose run [was faulty](#the-bond-check-of-crest) (not planned) | 1.40 [1.20, 1.64] | 15 |
| Control with the repeated run of GERLEX (not planned) | 1.38 [1.19, 1.60] | 16 |
| Control with the other compounds of CREST counted as missed | 1.31 [1.11, 1.55] | 16 |
| Control without conformers that have a new bond to the metal | 1.44 [1.20, 1.73] | 14 |
| Without conformers that have a new bond to the metal | 1.59 [1.33, 1.92] | 14 |
| KAJXUR as a failure (not planned) | 1.51 [1.21, 1.89] | 16 |
| KAJXUR and YESFOR as failures (not planned) | 1.39 [1.07, 1.80] | 16 |
| Without the complexes that need the fix of CREST | 1.51 [1.21, 1.88] | 11 |
| After a quarter of the evaluations | 1.64 [1.40, 1.93] | 16 |
| With the other compounds of CREST counted as missed | 1.63 [1.38, 1.93] | 16 |

All conformers of RACYOM and LIBWOJ have a new bond to the metal. The published CREST runs into its memory error for DOKTEF, GEJQAQ, HOLTOR, MIKGEU and RACYOM. The mean without the limits of 0.5 and 2 cannot be given, because CREST finds no conformer of four complexes.

Three complexes are similar. HOLTOR and HOLTUX have the same ligands and differ in the metal, and GEJQAQ also has four water molecules and two squarate ligands. If the three counted as one, the ratio would be 1.60 [1.34, 1.92], that of the recount 1.33 [1.09, 1.62], and that of the control 1.37 [1.16, 1.60]. The recount would then miss the limit of 1.10. This was not planned either.

## Cost

PyConSolv used 28% of the evaluations of CREST (geometric mean), and 32% all together. In the control, it was 25% (geometric mean). In four complexes, the search stopped before the end of its budget, because it had found nothing new for a long time.

The CPU times can only be compared for eight of the 16 complexes, because the processor ran at 40% of its base clock from 01:37 to about 10:10 on 28 December. For these eight, PyConSolv needed 48% of the CPU time of CREST all together (21.2 of 43.9 hours) and 22% of its evaluations. For the five of them in which the search used its whole budget, it needed about the same CPU time as CREST (99 to 120%). On average, one evaluation cost PyConSolv 2.5 times as much CPU time as CREST.

A part of the CPU time of the search comes from a slow library. The `tblite` package from PyPI contains the reference version of BLAS and LAPACK, and the one from conda-forge uses OpenBLAS. For the development complex IWEWAJ (63 atoms), one evaluation during an optimization takes 135 ms with the first package and 75 ms with the second one. CREST needs 85 to 90 ms for the same structures. In a whole search of this complex with 3,000 evaluations, the package from conda-forge lowers the CPU time per evaluation by 30%. For a molecule with 24 atoms, it changes nothing. The comparison used the slow library, because its rules had fixed the environment.

## What happened during the comparison

- **Panel.** The rule looked at 786 complexes and took 16 and six reserves. The SHA-256 sum of `panel.json` is `6e552a680e536ef4e4227fe82236756840776e0ff266693372a5236913298f8f`. No reserve was needed. All runs of CREST, also those of the control, and all searches ended without an error at the first attempt.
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
- HOLTOR and DOKTEF contain nickel(II) with six donors. Such complexes usually have two unpaired electrons, but the comparison treats all complexes as closed-shell singlets. Without these two, the ratio is 1.60 [1.34, 1.92] for the comparison, 1.43 [1.17, 1.74] for the recount, 1.37 [1.16, 1.60] for the control, and 1.31 [1.12, 1.52] for the control with the repeated run of GERLEX. This was not planned. The program now warns about such complexes.

The values for each complex are in [m10-coverage.csv](m10-coverage.csv). Its columns of the control contain the faulty run of GERLEX. In the repeat, 127 conformers are known, of which CREST finds 90.6% and PyConSolv 97.6%, with 723,390 and 189,064 evaluations.
