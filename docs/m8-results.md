# M8 results: flexible molecules against complete CREST ensembles

On 23 flexible molecules that were not used in development, PyConSolv finds 1.49 times as many conformers within 3 kcal/mol as one default run of CREST 3.1.0 (95% interval 1.33 to 1.67). It uses 37% of the energy evaluations and about 58% of the CPU time. The mean coverage is 97% against 63%. The lead is largest for long alkyl chains, and there is none for small molecules with up to six torsions.

- **Survival:** 72% of the first 300 force-field structures end as new low conformers, against 57% with the best earlier setting, at a third of the cost.
- **Generative model:** a model that learns the energies of torsion combinations gives 9% more conformers. Flow matching gives none.
- **Explicit water:** the search alone covers 75% of the population in water, no more than the complete list of CREST (77%). A new last step optimizes frames of the simulation. With it, PyConSolv covers 92.5%, 15.5 points more than CREST [9.4, 21.8].

The rules of the comparison were fixed beforehand in the [protocol](m8-protocol.md).

## The earlier comparison was wrong

The [M4 benchmark](m4-benchmark.md) reported PyConSolv 10.5 points ahead of CREST. It counted a conformer and its mirror image as two. The molecules were achiral, so both have the same energy, and CREST lists only one of them. With mirror images merged, CREST was 24.2 points ahead. The [M6 comparison](m6-results.md) had the same flaw. Its decision to keep the training-free default stands.

Both comparisons also kept only ten structures per method, fewer than most of the molecules have low-energy conformers. The present one uses complete ensembles.

## What changed in the search

Before, the search explored with MMFF94 and optimized the lowest conformers with GFN2. It now searches on the GFN2 surface itself (`--explore`). [The guide](ensemble.md#recommended-search) explains the method. These parts contributed most, measured on development molecules:

| Part | Effect |
| --- | --- |
| Clean-up that holds torsions within about 10° | 96% of the GFN2 minima of triethylene glycol in water survive it. A free MMFF94 optimization destroys about half |
| More room for the torsions if atoms still clash | Proposals of the learned model for dibutyl butylphosphonate start 8 instead of 38 kcal/mol above the lowest minimum. The same evaluations give twice as many new low conformers |
| Optimizer in internal coordinates | 8 gradients instead of 22 for triethylene glycol, 18 instead of 61 for tripropyl thiophosphoric triamide, 12 instead of 15 for a thiol ester with 12 torsions. The minimum was the same in 39 of 40 cases |
| Starting Hessian from MMFF94 | 7 to 41% fewer gradients on five of six molecules, 11% more on the thiophosphoric triamide |
| One GFN2 gradient before each optimization | Starts that would probably end too high wait. Without this selection, the search finds 25% fewer low conformers after 10,000 evaluations, 37% fewer after 20,000 and 28% fewer after 40,000 |
| NH₂ groups, amine inversion, amide flips and both sides of triple bonds as moves | The old search never turned an NH₂ group. 3-Aminopropanol went from 7–9 to all 15 known minima |

## Comparison with CREST

**The goal is met.** On the 23 held-out molecules, the search found 1.49 times as many low conformers as one default run of CREST 3.1.0 (95% interval 1.33 to 1.67, and the lower limit had to reach 1.10). Without regard to the directions of O–H, N–H and S–H bonds, the ratio is 1.50 [1.35, 1.67]. The search used 37% of the evaluations of CREST and about 58% of its CPU time. With a quarter of the evaluations of CREST, the ratio is 1.46 [1.30, 1.64], so the second test is met as well. The ratio of a molecule counts at most 2, as fixed in the protocol. This limit applied to seven molecules. Without it, the mean is 1.68 [1.37, 2.05].

![Conformers found by both programs for each molecule, and on average against the cost](m8-coverage.png)

*(a) Share of the conformers within 3 kcal/mol that each program found. Each row is a molecule, labelled with the number of its conformers. (b) Mean of this share against the evaluations allowed. The band and the error bar are 95% bootstrap intervals over the molecules.*

| Conformers | CREST | PyConSolv | Difference in points |
| --- | ---: | ---: | ---: |
| Within 1 kcal/mol | 86.4% | 99.5% | 13.1 [6.0, 22.8] |
| Within 2 kcal/mol | 74.6% | 97.9% | 23.3 [14.5, 32.9] |
| Within 3 kcal/mol | 63.1% | 97.4% | 34.3 [25.1, 43.8] |
| Within 3 kcal/mol, Boltzmann-weighted | 74.1% | 98.7% | 24.7 [16.2, 34.4] |

- **The lead depends on the molecule.** The ratio is 1.34 [1.08, 1.66] for 7 or 8 torsions, 1.38 [1.11, 1.72] for 9 or 10 and 1.77 [1.47, 2.13] for 11 or 12. Molecules with up to six torsions ended in a tie during development.
- **Much of it comes from long alkyl chains.** The 11 molecules with seven or more CH₂ groups in a row have a ratio of 1.81 [1.62, 2.03], the other 12 one of 1.24 [1.10, 1.41]. This split was made after the results were known.
- PyConSolv found more conformers than CREST for 22 of the 23 molecules, and at least 10% more for 21. The exception is F7-3, where CREST found all eight and PyConSolv seven. The eighth differs from one of the seven only by the rotation of a methyl group, which costs 0.7 kcal/mol.
- Both programs found the lowest conformer of every molecule but one. For the trisulfonic acid F7-6, the best structure of CREST lies 1.5 kcal/mol higher, and it found 4 of 28 conformers. Without this molecule the ratio is 1.47 [1.31, 1.65]. The cause was found later. CREST removes structures whose bonds differ from those of its input, and in F7-6, it counts contacts between two sulfur atoms as bonds. This check removes 24 of the 25 structures that only PyConSolv found. In the other 22 molecules, it removes none.
- Without the two molecules that contain an amide-type bond, the ratio is 1.47 [1.30, 1.66]. Without the three for which CREST restarted, it is 1.46 [1.30, 1.65].
- F9-5 is left out, because CREST refused it from both seeds. All searches finished at the first attempt, and the final optimization lost no structure of either program.

The result holds for other definitions of a conformer. Counted with the rules and default thresholds of CREST itself, the ratio is 1.45 [1.28, 1.64] with its current rule (`-sort`) and 1.38 [1.20, 1.59] with the older one (`-cregen`). This check was added after the results were known. The older rule does not recognize all structures that differ only in the numbering of equivalent atoms, and the list of CREST contains more of these.

A second seed was not run. The values for each molecule are in [m8-coverage.csv](m8-coverage.csv) and [m8-recount.csv](m8-recount.csv).

## Survival of force-field structures

How many force-field structures end as a new low conformer after optimization with GFN2? The earlier route optimizes the best 300 of 3,000 MMFF94 conformers. Its option `--merge-mirrors` skips mirror images.

| | Earlier, default | Earlier, `--merge-mirrors` | New search |
| --- | ---: | ---: | ---: |
| Surviving share of the first 300 structures | 45.5% | 57.3% | **71.8%** |
| Surviving share at equal cost | 45.5% | 57.3% | 60.0% |
| Evaluations per optimized structure at equal cost (median) | 59 | 61 | 17 |

- **More survive.** Of the first 300 structures, 14.5 points more survive than with the better earlier setting [9.6, 19.1], and they cost 31% of the evaluations. This row was added after the results were known. The protocol only planned the comparison at equal cost.
- **At equal cost, the search finds four times as many low conformers** (3.97 [3.13, 5.02]). By then it has optimized 4.5 times as many structures. Fewer conformers are left to find, so the share is no longer clearly better (+2.6 points [−2.8, 7.7]).
- The earlier route refuses to merge mirror images for molecules with a ring, so F7-4 is left out. Without merging, 89 of 300 structures survived there. The new search had optimized 738 at the same cost, and 520 survived.

The values for each molecule are in [m8-survival.csv](m8-survival.csv).

## Generative models

Does a learned generator help? Six variants of the search ran on the five development molecules with 9 to 12 torsions, three times each with 40,000 evaluations. They differ only in the learned generator that competes with the other moves. Two more variants with both models at once followed on 30 December 2026. The table shows the number of low conformers relative to the search without one, as the geometric mean over the molecules, with the range of the three runs:

| Learned generator | 10,000 | 20,000 | 40,000 |
| --- | ---: | ---: | ---: |
| Flow matching on the results so far | 0.94 (0.92–0.96) | 0.94 (0.94–0.95) | 0.96 (0.96–0.97) |
| Its control: the same data, each torsion drawn independently | 0.96 (0.95–0.98) | 0.96 (0.92–0.99) | 0.98 (0.96–1.00) |
| Pair model | 1.02 (0.99–1.04) | 1.07 (1.03–1.11) | 1.09 (1.07–1.11) |
| Pair model that also selects among kicks and segments (default) | 1.10 (1.04–1.21) | 1.09 (1.06–1.15) | 1.09 (1.08–1.11) |
| Default with flow matching as one more generator | 1.10 (1.04–1.23) | 1.09 (1.07–1.13) | 1.09 (1.08–1.11) |
| The same, but the pair model selects the best quarter of the draws from the flow | 1.10 (1.04–1.23) | 1.08 (1.06–1.14) | 1.10 (1.08–1.11) |

- **Flow matching does not help.** The search finds fewer conformers with it than without, and it does no better than its control. The probable reason is that it learns where conformers have been found, while the search needs low combinations that nobody has tried.
- **The pair model does.** It learns the energy instead, as a sum over torsions and pairs of torsions, and proposes untried combinations that should be low. It made 14 to 53% of the discoveries. The gain was largest for the molecule with most conformers, dibutyl butylphosphonate (19%), and absent where 40,000 evaluations find nearly everything.
- **Both together find no more than the default search.** After 40,000 evaluations, the two variants find 1.00 (0.99–1.00) and 1.00 (1.00–1.01) times as many low conformers. Flow matching finds 6 to 7 new ones per 1,000 evaluations and the pair model about 50, so the search gives flow matching only 4% of the evaluations.
- **The choice of what to optimize matters more than the generator.** If every new structure is optimized, the default search finds 28% fewer low conformers with 40,000 evaluations.

Flow matching remains available for the older route (`--policy flow`). The new search does not use it.

## Explicit water

Which share of the molecules in explicit water has a conformer that the ensembles contain? The reference is a simulation of each molecule with GAFF2 and TIP3P (4 ns, 27 copies) that starts from random structures and uses neither ensemble. F9-5 is left out, because CREST refused it.

**Planned comparison.** The protocol assigns every frame by its torsion wells. Up to 3 kcal/mol, the conformers of CREST cover 55.3% of the population and those of PyConSolv 68.6%, a lead of 13.3 points [7.7, 19.3]. CREST lists more than that. With everything it lists up to 4 kcal/mol, the limit of the protocol, it covers 61.7%, and the lead is no longer certain (+6.9 points [−1.5, 14.5]). Both programs together cover 68.7%. The rest of the population is in conformers that neither of them contains. The values for each molecule are in [m8-explicit.csv](m8-explicit.csv).

**Why so much is missing.** The search and the simulation use different energy models. Conformers that are common in water can lie high in GFN2 with implicit water, as in the trisulfonic acid F7-6. The torsion angles of one and the same conformer can also differ between the models, so that the frame falls into another well.

**A new last step.** `--explicit` therefore optimizes frames of the simulation with GFN2 now. Each frame counts for the minimum that it reaches, and minima that the search did not have are added to the result. This step was developed and tested after the planned results were known. For the test, 2,010 to 10,005 frames of each molecule were optimized. An ensemble covers a frame if it contains its minimum. The frames of each of the three groups of copies were only compared with minima from the other two groups, which are independent.

| Share of the population covered | Mean | Median | Lowest |
| --- | ---: | ---: | ---: |
| CREST, up to 3 kcal/mol | 60.3% | 60% | 0% |
| CREST, everything it lists (up to 6 kcal/mol) | 77.0% | 87% | 25% |
| PyConSolv, search alone (up to 3 kcal/mol) | 74.8% | 91% | 1% |
| PyConSolv, search and frames | **92.5%** | 94% | 65% |

- **With the frames, PyConSolv leads by 15.5 points [9.4, 21.8]** over everything that CREST lists. Its search alone does not (−2.3 points [−17.4, 11.1]). For four molecules CREST still covers more, by at most 8 points (F9-7).
- **A wider energy window would not be enough.** Of the frames, 68% lead to minima within 3 kcal/mol and 91% to minima within 6 kcal/mol. The number of conformers grows quickly with the window, so searching up to 6 kcal/mol costs far more than optimizing frames.
- **The frames confirm the comparison above.** They know nothing of either program. Of the conformers within 3 kcal/mol that they lead to, the search has 96.2% and CREST 72.0%.
- Search and frames together use 55% of the evaluations of CREST (geometric mean). The highest value is 108% (F11-8). The simulation itself takes 11 to 16 minutes on an RTX 5080 laptop GPU and is not included.
- The step stops when an estimated 5% of the population or less is missing, or after 10,000 frames. Only F11-5 is far from this limit. It is the molecule with the lowest coverage, and an estimated 21% is missing there.

The values for each molecule are in [m8-quench.csv](m8-quench.csv). All numbers of this section are populations of GAFF2 and TIP3P. They tell whether an ensemble contains the structures that such a simulation visits, not how well GAFF2 describes the molecule.

## Problems found in the code

Three independent reviews of the new code and our own checks led to the following corrections. Each has a test.

- An xTB job that crashed counted as a bad structure. It is now repeated once, and the search stops without storing anything if more than a tenth of a batch fails.
- Rotation about the axis of an internal triple bond was not sampled. About half of the conformers of alkynes were missing.
- The force-field start ignored a small budget.
- Two structures counted as the same start if their torsions agreed, even if an amine was inverted, an amide flipped or a ring puckered differently.
- Exchanging two equivalent branches of an atom, such as the methyl groups of an isopropyl group or the arms of a phosphonate, gives another conformer with the same torsions. The search took the two for one and skipped moves to the second. The pair model learned the energies of one for the other.
- In several classes of molecules, two conformers agreed in every angle that the search compared, so a known one hid the other. This concerned the puckering of partly conjugated rings such as chromanone, inversion at anilines and similar nitrogen atoms, amides of dialkylamines such as morpholine, and double bonds with a ring on one side. NH₂ groups had a similar problem. In 18 test molecules, 100 of 265 GFN2 minima were hidden, now none. With 4,000 evaluations (three runs each), the share of low conformers found rose from 73 to 79% for a benzodioxane and from 85 to 94% for an aniline. For a dipropyl amide the gain only came later in the search, from 91 to 94% after 16,000 evaluations. No development molecule has such a group. One of the 24 held-out molecules has an NH₂ group.
- Some molecules have a stereo element that neither SMILES nor RDKit describes, such as the axis of a 4-methylcyclohexylidene group or of a spiro compound. Next to a stereocentre, the search then listed conformers of two diastereomers together. Such input is refused now.
- Every molecule with a bond between two aromatic rings was refused, including biphenyl and bipyridine. Now this only concerns rings with three or more ortho substituents, which cannot turn past each other. For seven such molecules, searches with 4,000 evaluations found 150 of 155 low conformers. Direct GFN2 optimization of 300 random structures each found 110.
- Rings were only sampled by new embeddings, which rarely lead to some of their conformers. Now parts of a ring with eight or more atoms can turn about the line through two of these. For 12-crown-4, cyclodecanol and 11-undecanolide, both of two searches with 7,000 to 12,000 evaluations now find 25 of 25, 140 of 143 and 48 of 50 low conformers known from both programs. One CREST run each, with 73,500 to 80,000 evaluations, found 22, 132 and 42. Smaller rings gained nothing, so they keep the old method.
- The final list could contain a conformer twice, if two similar structures became the same one after a later optimization. This happened in 1 of 28 lists, with 6 of 59 conformers.
- Secondary amides without any other torsion, such as N-methylacetamide, were never flipped.
- The search gave up if all of the first optimizations failed.
- When a known conformer was found again with a slightly lower energy, the new structure replaced the old one, often in another numbering of equivalent atoms or as the mirror image. The stored torsions still described the old one. The pair model and the flow model start from these structures, so many of their proposals were not what they had asked for.
- A proposal method that did poorly at the start was hardly tried again. This hit the pair model, which needs data first and then became the most productive method for some molecules.
- Next to flat carbon and nitrogen atoms, torsions were only tried at staggered angles. For conjugated bonds such as the C–O bond of an ester, the correction first added twisted angles too, which cost many evaluations and misled the pair model. They now start planar.
- With enough data the learned model was the best method for dibutyl butylphosphonate, but two poor batches at the start could still keep it from being used. Runs with 60,000 evaluations therefore found anything between 2,680 and 3,500 low conformers. It now gets a batch whenever the data have grown by a quarter. Together with the looser clean-up this gives 3,430 and 3,710 in two runs.
- The pair model credited a start with the energy that it reached, even if it had relaxed to another combination of torsions. Now the original combination counts as strained.
- For more than 40,000 combinations the pair model only considered variants of a few dozen low conformers. It now ranks up to 600,000.
- In explicit solvent, states with different ring conformations were merged. Cyclohexanol went from 3 to 5 states, glycerol from 4 to 6.
- `found_in_second_half` compared unequal halves and looked better than it was.

## Limits

- One default run of CREST per molecule. Its other modes, repeated runs or longer metadynamics would find more.
- Coverage is measured against what the two programs found together. Minima that both missed do not count.
- The molecules are neutral, achiral, mostly acyclic and small (8 to 16 heavy atoms). Larger rings were only compared on three molecules, which also served for development.
- Soft torsions, such as those next to an ester group, have many shallow minima close to each other, and the search misses some of them. For ethyl 4-hydroxybutanoate it found 85% of 133 low minima with 20,000 evaluations and 89% with 60,000 (means of three runs). Direct optimization of random structures, which needs no assumptions, found 78 and 87%, and in the end also five minima that none of the searches had.
- About 3% of the optimized structures are saddle points with a very small imaginary frequency. The comparison corrects for them. In a normal run, `--frequencies` removes them.
- GFN2 with implicit water defines the minima. The populations in explicit water are those of GAFF2 and TIP3P.
- The coverage in explicit water with optimized frames was not part of the protocol.

## Reproduction

The scripts are in `tools/`, the raw data in `runs/m8/`, which is not part of the repository. Run them from the repository root with `PYTHONPATH="$PWD/src:$PWD/tools"` in an environment with tblite 0.8.0 and xTB 6.7.1. `JOBS` and `WORKERS` do not change the results.

| Step | Command |
| --- | --- |
| Molecules | `python tools/m8_panel.py` |
| CREST | `python tools/m8_crest.py held-out 59083 water JOBS` |
| Searches | `python tools/m8_search.py held-out 59083 water 0.4 JOBS WORKERS` |
| Scoring | `python tools/m8_score.py verify JOBS 59083 water held-out`, then `python tools/m8_score.py table docs/m8-coverage.csv 59083 water held-out` |
| Count with the rules of CREST | `python tools/m8_recount.py JOBS docs/m8-recount.csv 59083 water held-out` |
| Figure | `python tools/m8_figure.py docs/m8-coverage.csv docs/m8-coverage.png` |
| CPU time per evaluation | `python tools/m8_cpu.py run 0.15 OUTPUT_DIR F7-0 F9-0 F11-1` |
| Survival | `python tools/m8_survival.py run WORKERS 59083 water held-out`, then `python tools/m8_survival.py table docs/m8-survival.csv 59083 water NAMES` with all names except F7-4 and F9-5 |
| Survival of the first 300 structures | `python tools/m8_survival_first.py docs/m8-survival.csv 59083 water` |
| Generative models | `python tools/m8_generators.py run OUTPUT_DIR JOBS 1,2,3`, then `python tools/m8_generators.py score OUTPUT_DIR` |
| Both generative models at once | `python tools/m8_both.py run BOTH_DIR JOBS 1,2,3`, then `python tools/m8_both.py score BOTH_DIR OUTPUT_DIR` with the folder of the previous line |
| Explicit water | `python tools/m8_explicit.py simulate water 4 OPENMM_PYTHON held-out`, then `python tools/m8_explicit.py table docs/m8-explicit.csv 59083 water NAMES` with all names except F9-5 |
| Explicit water with optimized frames | `python tools/m8_quench.py run WORKERS 59083 water NAMES`, then `python tools/m8_quench.py table docs/m8-quench.csv 59083 water NAMES` |
| Mirror images in M4 and M6 | `python tools/m8_mirrors.py`, with ORCA 6.0.0 loaded |
