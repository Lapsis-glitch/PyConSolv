# M9 protocol: metal complexes against complete CREST ensembles

Status on 2026-12-24, 01:30: part 1 and the rules of part 2 are fixed, before the panel was drawn. The source code of the search is not final yet. It is fixed at the end of part 2, before the first search on a complex of the panel. CREST does not depend on it and can start earlier.

**Question.** Does PyConSolv find at least 10% more of the GFN2/ALPB minima of a transition-metal complex within 3 kcal/mol than one default run of CREST 3.1.0, with at most 40% of its energy and gradient evaluations?

This extends the comparison for organic molecules in [M8](m8-protocol.md) and uses the same scoring functions. Only the differences are described here.

## Part 1: complexes and CREST (fixed)

- **Source.** [tmQM](https://github.com/uiocompcat/tmQM) (MIT licence), transition-metal complexes from the Cambridge Structural Database with GFN2-xTB geometries. The held-out complexes come from the third of its files, SHA-256 `975c1772bcea10b87059a63da431f8b7a232c16b77590863703a3c3108b8019d`.
- **What was known before.** Development used the first file: 600 complexes for reading, a few hundred for tests of single parts, and three for comparisons with CREST. The second file was read for two lists (distances between metals and halogen atoms, alkylidenes) and is therefore not used. The third file was downloaded, but nothing in it has been looked at.
- **Rule.** `python tools/m9_panel.py 3 10 runs/m9/held-out` goes through the file in random order (seed 59083). It takes the first ten complexes that the search accepts, with 30–70 atoms, with 5–10 rotatable bonds and ring coordinates together, with a metal that is not in the panel yet, and that keep their bonds and the arrangement of their donors in an optimization with GFN2 in dichloromethane.
- **Scope.** Closed-shell complexes with one connected molecule. The search does not accept ligands bound through neighbouring atoms, such as alkenes, cyclopentadienyl and arenes, and bonds between metals. In the first file, 168 of 600 complexes were refused for such reasons.
- **Surface.** GFN2-xTB with ALPB dichloromethane.
- **Program.** CREST 3.1.0 (build and checksum as in M8), `--imtdgc --gfn2 --alpb ch2cl2 -T 4`, `--chrg` for ions, all other settings at their defaults, starting from the geometry in tmQM. One run per complex. A run that fails is repeated once. If that fails too, the complex is left out and named.
- **Command.** `python tools/m9_compare.py crest runs/m9/held-out 5 4`

Amendment on 2026-12-24, 01:35, before any CREST run: the first attempt to draw the panel stopped at its tenth complex with an error message. The identity rule had taken groups with three equal ends, such as CH₃ and CF₃ or CH₃ and C(CH₃)₃, for equivalent. This is corrected, and the panel was drawn again from the beginning with the same rule and seed. Only the error message was read, not the list of the nine complexes.

Second amendment on 2026-12-24, 02:20, before any CREST result: the file holds only nine metals with a complex that fits the rule. The script went through all 37,497 entries, and 8,688 of them fulfilled every other condition but repeated a metal. The panel therefore has nine complexes instead of ten. Only these counts were read.

Third amendment on 2026-12-24, 04:00, before any CREST result was read: the rule for a donor that has left its place, as described in part 2, is new. Before, a change of the angle between two donors by more than 40° or a change of handedness counted as another compound. A nickel complex from the first file showed that this was too strict: all of its low conformers bend by more, although every donor keeps its place. The panel was drawn with the old rule, so it contains no complex that bends this much in the first optimization. It was not drawn again.

Fourth amendment on 2026-12-24, 05:35, before any CREST result was read and before the first search: two sentences of part 2 are new. What a search finds beyond its budget does not count for it, which makes the comparison stricter for PyConSolv. A free donor atom may bind to any metal and not only to labile ones, which the code had allowed from the beginning. The source code is final from now on, see the end of part 2.

Fifth amendment on 2026-12-24, 12:15, before any result was read: at 08:47 the disk of the computer ran full and all programs stopped. This cut off two CREST runs and three searches. They start again from the beginning with the same settings, the same source code and the same seeds. The six CREST runs and three searches that had finished before were kept. CREST had already failed twice for one more complex, because it refused the bonds of the structure, so that complex is left out as described above. Until now, only the numbers of finished runs were read.

Note on 2026-12-24, 12:35: at 12:19, a line of a log file showed the name of one complex by mistake, without any result. The source code had been final since 05:35.

Sixth amendment on 2026-12-24, 20:05, corrected at 20:20, before any result was read: seven of the eight searches are finished. The last one slows down as it finds more structures, because a filter for unlike structures is off for complexes with many equivalent atoms. After five hours, it had used about 203,000 of its 278,248 evaluations. (The first version of this note said a quarter, because it left out the force-field clean-ups.) A copy of this search now goes on with the faster filter of commit `b77bf8b`, which replaces the old one in memory. All source files are the frozen ones. The copy read the 2,462 finished batches from their records and compared the input of each with its own. All were the same, so the filter did not change the search. Both searches go on to the end. The result of the copy is used as soon as it is there. If the original search gives other conformers in the end, its result counts. The CPU time of this complex is put together from both runs until the original has finished.

Note: the results were opened on 2026-12-24 at 20:36, after all eight complexes had been scored. The original search for TUXLEE ended at 22:52. Its `search.json` is identical to that of the copy.

## Part 2: search and comparison (rules fixed at 01:30, source code at 05:35)

- **Search.** One run per complex with the public command (`--xyz`, `--charge`, `--refine gfn2 --solvent dichloromethane --explore N`), seed 59083 and all other options at their defaults. N is 0.4 times the evaluations that CREST counted. `python tools/m9_compare.py search runs/m9/held-out 0.4 JOBS WORKERS`. A run that fails is repeated once from seed 59084. If that fails too, the complex gets a ratio of 0.5. The search checks its budget between batches and can exceed it by some hundred evaluations. Conformers that it finds beyond the budget do not count for it.
- **What is a conformer.** The same rule as in M8, with these additions for complexes: the ends of symmetric groups such as CF₃ and C(CH₃)₃ are not compared, and no single atom may be further than 1.2 Å from its counterpart.
- **What is another compound.** A minimum does not count if a bond of the input is broken or a new one has formed, if its stereochemistry differs, or if a donor has left its place around a metal that keeps the arrangement of its donors. These are metals with four or six donors, apart from labile ones (the list is in `docs/ensemble.md`). A donor has left its place if the directions of the bonds to the metal fit those of the input better after two or more donors have been exchanged. The arrangement may bend by any amount below that. Around all other metals, any arrangement counts as a conformer. A free donor atom may bind to any metal in addition. Equivalent ligands or atoms that have only changed places are the same compound. The same function judges the structures of both programs.
- **Scoring.** `python tools/m9_compare.py verify runs/m9/held-out WORKERS` and `table`. Both ensembles are optimized with xTB (very tight), pooled and grouped, and Hessians of up to 40 random classes per group give the share of true minima, as in M8.
- **Nothing is opened early.** The structures and results of the panel are not looked at before all complexes are searched and scored. The log files of CREST show only names, numbers of conformers and cost.

**Primary endpoint.** The coverage ratio of a complex is the coverage of PyConSolv divided by that of CREST, limited to the range from 0.5 to 2. The endpoint is the geometric mean over the complexes with its two-sided 95% confidence interval from Student's t distribution of the logarithms. **The goal is met if the lower limit is at least 1.10.** Any other result is reported as goal not met.

**Second test.** Only if the goal is met, the same limit is tested for what the search had found after 0.25 of the evaluations of CREST.

**CPU time** is reported but does not decide anything. Other programs run on the same machine during these runs, and each program shares the processor with itself and with them.

**Secondary endpoints**, without a claim of their own:

- The ratio if every other compound that CREST found within 3 kcal/mol counts as a conformer that PyConSolv missed (`ratio_all`).
- Windows of 1 and 2 kcal/mol, coverage weighted by Boltzmann factor and degeneracy, and differences in points.

**Named examples outside the statistics.** Two complexes from the literature are treated in addition, because they are typical uses: a molybdenum imido alkylidene catalyst for olefin metathesis (97 atoms) and a copper complex of a calixarene (252 atoms). They were chosen by name and used during development, so they prove nothing.

**Known limitations.** Nine complexes, one run of each program, small to medium size. GFN2 is less accurate for complexes than for organic molecules. The comparison says how completely the programs find the minima of this method, and not how good these minima are.

### Checksums and environment

First 16 digits of the SHA-256 sums:

```text
7bea53296c6ee627  src/PyConSolv/ensemble/__init__.py
0a62688f40ffb49d  src/PyConSolv/ensemble/__main__.py
d268208ada17fa53  src/PyConSolv/ensemble/adaptive.py
30c09577f62ad3e6  src/PyConSolv/ensemble/backends.py
ef31256131b652fa  src/PyConSolv/ensemble/complexes.py
3438ed48190fc40d  src/PyConSolv/ensemble/explore.py
d11248cadd22c9e1  src/PyConSolv/ensemble/flow.py
b07ede9253df0c5c  src/PyConSolv/ensemble/identity.py
88a5b96722812c45  src/PyConSolv/ensemble/mace_worker.py
d9add0d9102fd46d  src/PyConSolv/ensemble/optimizer.py
8a505e39cc8a25d4  src/PyConSolv/ensemble/pairs.py
b0986b71bf06f8e5  src/PyConSolv/ensemble/search.py
7a21fe6942ad9a12  src/PyConSolv/ensemble/surface.py
26d96055b9bc5568  src/PyConSolv/ensemble/workflow.py
1fe38919e3385dd5  src/PyConSolv/sampling/molecule.py
c0ca5ca0765e8607  src/PyConSolv/misc/torsions.py
485e8b795061567f  tools/m9_panel.py
e0fa4ddebafc3e80  tools/m9_compare.py
81b6a582c7097132  tools/m8_score.py
d424a2b73a0936df  tools/m8_crest.py
04b785f8d56a087b  tools/m8_search.py
```

The code with these sums is commit 5d308c4. All searches and all CREST runs of this comparison use it. Two options that came later, `--dft-cores` and `--no-dft-frequencies`, changed `__main__.py`, `backends.py` and `workflow.py` in `src/PyConSolv/ensemble`. They only concern the ORCA stage, which this comparison does not use. Later, `workflow.py` was also changed to accept g-xTB for complexes, and all searches of this comparison use GFN2. Complexes with more than 80 atoms now get more force-field steps for each start and fewer starts (`search.py`, `complexes.py` and `explore.py`). Those of this comparison are smaller, so their searches stay the same. The output now also names bonds to a metal that the input does not have (`complexes.py`, `workflow.py`, `__main__.py`), and the new option `--no-new-bonds` drops such structures (also `explore.py`). Without this option, three searches gave the same records as before, number by number. The same holds for a faster filter in `identity.py`, which sorts out unlike structures before they are compared. It saves time in long searches of complexes with many equivalent atoms.

Python 3.10.13, NumPy 1.26.0, SciPy 1.15.1, RDKit 2024.9.1, tblite 0.8.0, xTB 6.7.1 (SHA-256 of the executable `debf27a9e0fa4bfb5ca75aafe4b90d8211f08ec2f4a482f375a4987212eaa12a`), each process with one numerical thread.

## Third example: methylcobalamin

*Written on 25 December 2026, before the first search, parametrization or simulation of this complex.*

Methylcobalamin, vitamin B₁₂ with a methyl group at cobalt, has 183 atoms. It is the third metal complex of the [PyConSolv paper](https://pubs.acs.org/doi/full/10.1021/acs.jcim.3c00798). In contrast to the other two, it was not used in development. Only its relative vinylcobalamin (YUCCAB) is among the 34,970 complexes with which the rules for the input were checked. This example shows how the program copes with a large, flexible complex in water. It is not a comparison with CREST and says nothing about the goal above.

**Known before the runs.** The search accepts the crystal structure, recognizes its 14 stereocentres at carbon, rejects a structure with any of them inverted, and finds 48 of 48 random starting structures usable. In the crystal, the complex has no hydrogen bond to itself by the definition below.

**Input.** The crystal structure at 100 K from [Randaccio et al.](https://doi.org/10.1021/ic0001199), entry [4321144](https://www.crystallography.net/cod/4321144.html) of the Crystallography Open Database (public domain), without the water of the crystal. Only the hydrogen atoms are relaxed, with GFN2 and ALPB water.

**Program.** Commit `5c924f2` without changes. If an error forces a change, the results before and after it are reported separately.

**Search.** Two searches in GFN2 and ALPB water with seeds 1 and 2, 40,000 evaluations each and the default window of 3 kcal/mol. Questions:

- Do the lowest energies agree within 0.1 kcal/mol?
- Which share of the conformers that both have found together does each one list, and which share did only its second half find?
- How far is the conformer of the crystal above the lowest one?

**Parameters.** `pyconsolv` with BP86-D4/def2-SVP and CPCM water, the method of the paper. The terms at cobalt come from the Hessian of a region of 67 atoms (`--independent`, radius 4 Å), which contains the corrin ring, the benzimidazole and the methyl group. The complex itself keeps the geometry of the crystal (`--noopt`).

**Explicit water.** `--explicit` with at least 10 ns and three independent groups of copies, extended if the groups disagree and time allows. The result counts as converged for a torsion if the shares of its wells differ by less than 10 percentage points between any two groups. This is judged for each torsion of the side chains and of the nucleotide loop. Combinations of all torsions are too many to converge.

**Hydrogen bonds.** One counts if a hydrogen atom on nitrogen or oxygen is closer than 2.5 Å to a nitrogen or oxygen atom that does not bind cobalt, with an angle of more than 120° at the hydrogen atom and at least four bonds between the two heavy atoms. The mean number per structure is compared between the conformers of the search, weighted with their Boltzmann factors, and the simulation. The paper reports many of these bonds in implicit solvent and few in explicit water. This is confirmed if the simulation has at most half as many as the search.

**Comparison with experiment.**

- The mean Co–C and Co–N lengths of the simulation should be within 0.03 Å of the crystal structure (1.979 Å to the methyl group, 2.163 Å to the benzimidazole, 1.874 to 1.921 Å to the corrin ring).
- In solution, NMR spectroscopy indicates a water molecule that is bound to three groups of the nucleotide loop ([Tollinger et al.](https://doi.org/10.1002/(SICI)1522-2675(19991006)82:10%3C1596::AID-HLCA1596%3E3.0.CO;2-K)). In the crystal, a water molecule lies between the NH group of the side chain *f* (2.99 Å), the hydroxy group of the ribose (2.74 Å) and an oxygen atom of the phosphate (3.23 Å). The simulation is analysed for water molecules that are within 3.5 Å of all three groups. Only the abstract of the NMR study was available, so its three groups may be others.

**Known limits.** Cobalt keeps its six bonds, so forms without the bond to the benzimidazole cannot appear. Antechamber makes the methyl group at cobalt about 5° too flat.
