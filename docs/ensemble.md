# Conformer search

This experimental Linux/WSL workflow finds the low-energy conformers of one neutral organic molecule or of one [metal complex](#metal-complexes). It can search directly with GFN2-xTB in implicit solvent, refine with DFT, and measure how populated each conformer is in explicit solvent. Every energy model gets its own ranked ensemble.

## Start from a checkout

Use the Python environment that contains RDKit, NumPy, SciPy and the project dependencies. From the repository root, run

```bash
export PYTHONPATH="$PWD/src"
python -m PyConSolv.ensemble --smiles OCCO --attempts 50 --output runs/eg-search
```

Open `runs/eg-search/mmff.sdf` in a molecular viewer. The first structure is the lowest-energy MMFF94 representative. The file contains explicit hydrogens, ranks, relative energies in kcal/mol, Boltzmann weights and source identifiers. After installing this checkout or its wheel in a dedicated environment, `pyconsolv-ensemble` provides the same commands. A pre-existing 1.1 installation will not have this entry point.

This quick form only uses the force field in vacuum. MMFF94 ranks conformers poorly and lacks many of the minima that exist in solution, so use it for a first look only.

## Recommended search

Search on the GFN2-xTB surface in implicit solvent:

```bash
module load xtb/6.7.1
conda install -c conda-forge 'tblite-python>=0.6'     # once; makes the search faster
python -m PyConSolv.ensemble --smiles OCCOCCOCCO --refine gfn2 --solvent water \
    --explore 40000 --workers 16 --output runs/glycol
```

The search takes its energies and gradients from the [tblite](https://tblite.readthedocs.io) library, which implements the same GFN2-xTB and ALPB models as xTB. The program needs version 0.6 or newer, because the solvent models of version 0.4 differ from those of xTB. Without tblite, the search starts the xTB program for every gradient, which takes longer. The package from PyPI (`python -m pip install 'tblite>=0.6'`) contains a slow library for linear algebra, so the one from conda-forge is better for complexes:

| CPU time per gradient | xTB program | tblite from PyPI | tblite from conda-forge |
| --- | ---: | ---: | ---: |
| Triethylene glycol, 24 atoms | 22 ms | 3.6 ms | 4.0 ms |
| Complex HOBSEA, 49 atoms | 71 ms | 45 ms | 29 ms |
| Complex KIQDAT, 55 atoms | 63 ms | 36 ms | 26 ms |

The energies are the same. A whole search gains less, because it has other steps: a short one for triethylene glycol took 2.8 times the CPU time without tblite, and short ones for the two complexes hardly differed. Small numerical differences can lead a search to a few other conformers. For triethylene glycol, 74 of 78 were the same with and without tblite.

For 23 flexible molecules that were not used in development, this search found 97% of the known conformers within 3 kcal/mol. One default run of CREST 3.1.0 found 63%, with 2.7 times as many evaluations. [The results](m8-results.md) show how this depends on the molecule.

`--explore CALLS` is the budget in xTB energy or gradient evaluations, the same unit in which CREST reports its cost. A force-field clean-up counts as one evaluation, because it takes about as long. The search stops earlier if its second half has found nothing new, or its last three quarters for a metal complex. The budget that a molecule needs depends on the number of its low conformers. The table lists the share of all known conformers within 3 kcal/mol that searches in water had found:

| Molecule | Torsions | Conformers | 10,000 | 20,000 | 40,000 | 80,000 | 160,000 | 320,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5-Hydroxypentanesulfonic acid | 7 | 83 | 86% | 93% | 95% | 99% | | |
| Undecanenitrile | 8 | 1,119 | 87% | 99% | 100% | | | |
| 6-Chloro-6-ethylundecane | 9 | 819 | 89% | 96% | 98% | 99% | 100% | |
| Triethylene glycol | 9 | 2,160 | 30% | 55% | 85% | 96% | | |
| *N*,*N*′,*N*″-Tripropylthiophosphoric triamide | 9 | 1,520 | 23% | 44% | 72% | 84% | 93% | |
| Methyl 11-sulfanylundecanoate | 12 | 2,052 | 22% | 44% | 62% | 76% | 84% | 91% |
| Dibutyl butylphosphonate | 11 | 9,353 | 5% | 12% | 25% | 46% | 72% | 94% |

Of 13 molecules with up to six torsions, 12 needed 2,500 to 20,000 evaluations for 92 to 100%. Ethyl 4-hydroxybutanoate is harder, because its soft ester torsions have many shallow minima. There the search found 85% with 20,000 and 89% with 60,000.

- `search.sdf` is the result: all conformers up to `--window` (default 3 kcal/mol) above the lowest one, with relative energies and Boltzmann weights. Their energies are converged to about 0.01 kcal/mol.
- `summary.json` has the course of the search. `found_in_second_half` is the share of these conformers that only the second half of the search has found. If it is large, use a new directory with a larger budget. Below 0.05 a longer search would hardly find more, although conformers that none of its moves can reach leave no trace in this number.
- Add `--frequencies` to optimize each conformer again with the xTB program and very tight convergence, and to verify it with a Hessian. The result is then `gfn2.sdf`. This can cost several times more than the search itself.

How it works: force-field conformers and moves of known GFN2 minima are cleaned up with MMFF94, compared with everything seen before, judged by one GFN2 gradient and only then optimized. Duplicates are dropped along the way, and structures that will probably end outside the energy window have to wait.

- **Proposals.** New force-field minima, imposed hydrogen bonds, torsion kicks, transplanted torsion segments, turned parts of large rings and well combinations from a learned energy model compete for the budget according to what their latest structures promise. The learned model has terms for single torsions and pairs of torsions. It improves with the data, so it is tried again whenever these have grown by a quarter. It also selects the most promising of several kicks and transplants.
- **Clean-up.** Half of the GFN2 minima of a glycol in water disappear when MMFF94 relaxes them freely. Some proposals, therefore, keep their torsions within about 10°. They get more room only if a clash remains.
- **Equivalent atoms.** All structures are numbered so that exchangeable branches, such as the methyl groups of an isopropyl group, are arranged in the same sense. Each conformer is compared in all its equivalent numberings and, for achiral molecules, with its mirror image.
- **Forecast.** From the first gradient, the force-field Hessian and the starting energy the search predicts how much energy a structure will lose. It learns from the outcome of each optimization how far off such predictions are and what an optimization costs. A structure is optimized when it promises more new conformers per evaluation than further proposals would. Otherwise it waits and is judged again later.
- **Optimizer.** It works in internal coordinates (bonds, angles and torsions), starts from the force-field Hessian and typically needs 7 to 20 gradients where xTB's own optimizer needs 20 to 60.
- **Metal complexes.** Their force field is UFF, which destroys many of their GFN2 minima. Structures made from known minima are, therefore, only freed from clashes. The optimizations start with a GFN2 Hessian of the relaxed input. It costs six evaluations per atom and is left out if that is more than a tenth of the budget. In a test with six complexes, an optimization then took 19 to 37 gradients on average, compared with 38 to 53 with the Hessian of UFF. The same proposals led to 12% fewer different low minima, which the search makes up for by trying more of them. An optimization ends early if its next step leads to a known minimum or if it stays too high above the window. One more kind of proposal pulls C–H bonds to the metal, because turning torsions rarely leads to conformers with such an agostic bond.

## Populations in explicit solvent

Implicit solvent finds conformers more reliably than it weighs them, and some that are common in solution lie above the energy window of the search. Add `--explicit NS` to simulate the molecule in explicit solvent, count how often each conformer occurs and add those that the search did not have:

```bash
python -m PyConSolv.ensemble --smiles OCCOCCOCCO --refine gfn2 --solvent water \
    --explore 40000 --workers 16 --explicit 8 --output runs/glycol
```

The result is `explicit.sdf`. This needs AmberTools and OpenMM 8 and is only practical on a GPU. If OpenMM lives in another environment, name its interpreter with `--openmm-python`. See [populations in explicit solvent](refinement.md#populations-in-explicit-solvent) for the method, how to judge convergence, and the form for an existing SDF file.

## Metal complexes

```bash
python -m PyConSolv.ensemble --xyz tests/Testfiles/complexes/HUJMUU.xyz --refine gfn2 \
    --solvent dichloromethane --explore 10000 --workers 16 --output runs/schrock
```

This example is a molybdenum catalyst for olefin metathesis, of the type developed by Schrock. `--xyz` takes one closed-shell complex with all hydrogen atoms, for example a DFT geometry. Add `--charge` for an ion. The program works out bonds, bond orders and donors from the distances and prints what each metal is bound to. Check this line before you wait for the search. The result is written as `search.sdf` and, for programs that do not read metals from SDF, as `search.xyz`.

For 16 complexes of late transition metals that were not used in development, this search found on average 1.65 times as many conformers as one default run of CREST 3.1.0 (95% interval 1.40 to 1.93), with at most 40% of the energy evaluations. A part of the lead arises because CREST removes structures whose bonds to the metal change slightly. Without these structures, the ratio is 1.41 (1.17 to 1.71) for the 13 complexes that still have conformers. Against new runs of CREST without this step around the metal, it is 1.43 (1.23 to 1.67), or 1.38 (1.19 to 1.60) with a repeat of one faulty run. In 14 of the 16 complexes, both programs then find the same lowest conformer. More GFN2 conformers are not always better ones. In two palladium complexes, GFN2 gets the bonds at the metal wrong. CREST found conformers with the right bonds there, and this search did not. The program has been [corrected](m10-results.md#a-correction-after-the-comparison) for one of them. [The results](m10-results.md) show the details. Optimize the conformers of a complex with DFT before you use them. DFT energies at the GFN2 geometries are not enough. For one of the palladium complexes, they gave a difference of 20 kcal/mol between two conformers, and after the optimization, it was [0.1 kcal/mol](m10-results.md#the-lowest-conformers-with-dft). Optimize the input as well, as `--dft 2` or more does. In five of nine complexes, it ended lower than the one or two conformers of this search that were optimized, by 0.2 to 2.6 kcal/mol. Optimize more than the first few conformers. In a silver complex, the best one was only at place 24 of 52. In [an earlier comparison](m9-results.md) with eight less flexible complexes, the search was no better than CREST (1.02, 95% interval 0.66 to 1.57). It has been improved since.

The table lists the share of all known conformers within 3 kcal/mol that the current version had found after different numbers of evaluations for the eight complexes of the earlier comparison. For other complexes it can be lower, because the search was improved with these eight. Searches that found nothing new for a long time ended early.

| Complex | Metal | Torsions | Conformers | 5,000 | 10,000 | 20,000 | 40,000 | 80,000 | 160,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IBAFEY | Hg | 5 | 4 | 80% | 80% | 100% | 100% | | |
| SAWGAB | Ni | 6 | 7 | 71% | 71% | 100% | 100% | | |
| DATWOM | Pd | 4 | 13 | 77% | 85% | 85% | | | |
| EGEHII | Zn | 4 | 13 | 77% | 77% | 85% | 85% | | |
| LAHYUO | Pt | 6 | 66 | 69% | 74% | 82% | 88% | 92% | 95% |
| TUXLEE | Cd | 6 | 151 | 4% | 24% | 40% | 68% | 81% | 93% |
| ESEWUU | Au | 8 | 154 | 38% | 60% | 72% | 85% | 88% | 96% |
| PAWKOQ | Cu | 4 | 160 | 25% | 46% | 58% | 69% | 80% | 91% |

The largest complex so far has 252 atoms. A search with 40,000 evaluations found 72% of its known conformers within 6 kcal/mol. The lowest one was not among them. It lies 1.0 kcal/mol below the best one of this search ([results](m9-results.md#copper-complex-of-a-calixarene)). A smaller but flexible complex can be even harder. Two searches of methylcobalamin (183 atoms) with the same budget and different seeds had no conformer in common, and their lowest energies differed by 2.5 kcal/mol ([results](m9-results.md#methylcobalamin)). For such complexes, compare several searches with different values of `--seed`. If two of them end at the same conformer, there can still be a lower one. Run them side by side with fewer `--workers` each. Later in a search, each batch has only a few structures to optimize, so most of 20 workers would wait.

**What the search covers.** All ligands are as flexible as organic molecules. They also turn about their bonds to the metal, and chelate rings change their shape. A free donor atom, such as the oxygen atom of an amide, may bind to the metal as well. Labile metals and those with a number of donors other than four or six may rearrange. Labile are alkali and alkaline earth metals, Sc, Y, lanthanides, Cu, Ag, Zn, Cd, Hg, Ga, In, Tl, Sn, Pb and Bi. A few things stay as they are in the input:

- all bonds to the metal, so no ligand binds through an atom next to a donor as well. GFN2 can make such bonds by mistake, for example [between palladium and the carbon atom of a xanthate](m10-results.md#the-lowest-conformers-with-dft),
- the arrangement of four or six donors around any other metal, so cis or trans, fac or mer, Λ or Δ. The donors may bend, for example from a square toward a tetrahedron, as long as no two of them change places,
- the orientation of ligands with a double bond to the metal, such as a syn or anti alkylidene. A bent imido ligand has no such forms, so its bend can turn to any side. The same holds for M=N=C groups and for allenes that are bent by up to 30°,
- stereocentres. A donor atom is one too if it carries different groups, such as the nitrogen atom of a bound secondary amine or the sulfur atom of a thioether,
- double bonds, for example of imines, and the axes of biaryls that are too crowded to turn. Double bonds to phosphorus, and those that the input twists by more than 60°, can turn. So can axes in chelate rings of five atoms, and those in rings of six atoms with fewer than four substituents next to the axis.

These are different compounds or isomers that rarely interconvert. To compare them, search each one with the same options and compare the energies in `search.json`. If optimizations end in such a compound, the program says how many and how stable they are. `changed.xyz` has the lowest structure of each kind. A warning appears if the input itself is not stable with GFN2. In parentheses it names what changed. `collapse` means that a donor falls into the metal while the energy drops without end. GFN2 has such holes for some metals, for example iron, and is then the wrong method for the complex.

**Two equivalent arms.** A ligand can have two equivalent arms of which only one is bound. If both come close to a metal with four or six donors that is not labile, the search can list the conformer twice, with the names of the two arms exchanged. In rare cases, it drops a structure in which the free arm has replaced the bound one. In [a palladium complex](m10-results.md#equivalent-arms), only 630 of 1120 entries were different conformers. `--dft` optimizes each conformer once.

**What it does not cover.** Ligands bound through neighbouring atoms, such as alkenes, cyclopentadienyl and arenes, metal–metal bonds, and radicals or high-spin complexes. The program refuses such input, but it cannot recognize a high-spin complex with an even number of electrons. It only warns about nickel(II) with six donors, which usually has two unpaired electrons. Carboxylates, nitrates and similar ligands with two donors do not belong to these ligands, although the atom between the donors is close to the metal. The program also refuses a few complexes with so much symmetry that their equivalent atoms can be numbered in more than 150,000 ways, for example with many isopropyl groups. Several triphenylphosphines are no problem.

**Which energies to trust.** GFN2 finds the structures. Its energies are less reliable for metals than for organic molecules, so add `--dft 10` to optimize the best ten with r²SCAN-3c. For a large complex, give each ORCA job several cores with `--dft-cores 8` and leave out the frequencies with `--no-dft-frequencies`. Together with `--workers`, this must not exceed the cores of the machine. Each job ends after one hour, which is too short for many complexes. Raise this limit with `--timeout`, for example to 36000 seconds.

For some complexes, this is not enough. The program says if the input relaxes to a structure more than 3 kcal/mol above the lowest conformer. Take this as a warning if the input is a DFT minimum. For [a molybdenum catalyst](m9-results.md#molybdenum-catalyst-for-olefin-metathesis), GFN2 puts the DFT minimum 13 kcal/mol above its lowest conformer, so the search does not list it. For [methylcobalamin](m9-results.md#methylcobalamin) in implicit water, it puts the conformer of the crystal 9.5 kcal/mol above a folded one, whereas the two differ by only 1.1 kcal/mol in DFT single points at these geometries. With `--dft 2` or more, the input of a complex, therefore, takes the last place, unless one of the other structures is the same conformer. The program then says how far it is above the lowest conformer. If it is the lowest one itself, the search ranks this complex wrongly and can have missed better conformers, too. Structures that DFT turns into another compound do not count, and the program names them with their energies. Use its conformers only as starting structures, for DFT or for `--explicit`.

GFN2 can also get the bonds at a metal wrong. It may, for example, bind a triflate through a second oxygen atom, or a methoxy group to copper(I). It also exaggerates contacts between C–H bonds and the metal. In a palladium and a nickel complex, r²SCAN-3c opened them from 1.95 to 3.53 Å and from 1.78 to 2.69 Å. The program says in how many conformers a free donor atom or a C–H bond has bound to a metal, and `search.xyz` names these bonds behind the energy of the conformer. In the same way, it names bonds to a metal that are more than 0.25 Å longer than in the input. Such a stretched bond was the mistake of GFN2 in [another palladium complex](m10-results.md#a-correction-after-the-comparison). Compare the lowest structures with one that is optimized with DFT, above all the distances and angles at the metal. If these bonds are not real, repeat the search with `--no-new-bonds`, which drops all structures that have one and does not pull C–H bonds to the metal. Contacts of this kind that the input has itself do not count as new. If a contact is just too long in the input to count, it only counts later if it is at least 0.3 Å shorter. `--dft 10` alone is no remedy, because the ten lowest structures can all have the same wrong bond. For a molybdenum catalyst with two triflates, the normal search found 41 conformers, and only four of them had no such bond. With the option and the same number of evaluations, it found 14. For a second opinion, search on the g-xTB surface with `--refine gxtb --gxtb /path/to/xtb`. This is slower, only possible in vacuum, and does not replace the comparison with DFT. The solvent alone can change the order. For [a molybdenum catalyst](m9-results.md#molybdenum-catalyst-for-olefin-metathesis), DFT puts a structure with such an additional Mo–O bond 0.9 kcal/mol below the published one in vacuum, but 2.3 kcal/mol above it in dichloromethane.

**In explicit solvent.** GAFF2 has no metals. `--explicit` therefore needs a finished AMBER topology of the complex without solvent, such as `MCPB_setup/LIG_dry.prmtop` from the `pyconsolv` command:

```bash
python -m PyConSolv.ensemble --xyz complex.xyz --refine gfn2 --solvent chloroform \
    --explore 10000 --workers 16 --explicit 10 --topology MCPB_setup/LIG_dry.prmtop \
    --output runs/complex
```

The order of the atoms in the two files can differ. The ligands must have the same arrangement at the metal, or the program stops before the search. [More on this step](refinement.md#metal-complexes-in-explicit-solvent).

## Force-field route with DFT

To promote up to four MMFF conformers into implicit water, spend up to two additional GFN2-xTB attempts on original geometries, and refine one candidate with DFT, use

```bash
module load orca/6.0.0 xtb/6.7.1
python -m PyConSolv.ensemble --smiles OCCO --attempts 24 --seed 41 \
    --refine gfn2 --limit 4 --rescue 2 --frequencies --solvent water \
    --dft 1 --workers 2 --output runs/eg-solution
```

The example requires local licensed ORCA and xTB installations. Substitute executable paths with `--orca` and `--xtb` if needed. The output stages are MMFF94 in vacuum, GFN2-xTB with ALPB water, and r²SCAN-3c with CPCM water. Each ORCA job includes a frequency calculation, unless you add `--no-dft-frequencies`. Then nothing confirms that the result is a minimum. Large jobs can take considerable time and disk space. A value of zero for `--dft` disables the DFT stage. The workflow never submits external jobs.

## Which route should I use?

| Route | Options | Meaning |
| --- | --- | --- |
| Local screening | No extra options | MMFF94 optimization in vacuum |
| Independent baseline | `--policy etkdg` | Each attempt starts with a new ETKDGv3 embedding except the supplied input |
| Uniform archive | `--policy uniform` | Uniform draws from currently eligible parents |
| Search on GFN2-xTB | `--refine gfn2 --explore 40000` | Recommended. Vacuum or ALPB solvent. Add `--dft 10` to pass the best ten to ORCA |
| GFN2-xTB | `--refine gfn2` | Refines the lowest MMFF94 conformers only. Vacuum or ALPB solvent |
| g-xTB | `--refine gxtb --gxtb /path/to/xtb` | Separate xTB build with the `--gxtb` flag, vacuum only |
| MACE-OFF23 | `--refine mace --mace-python /path/to/python --mace-model /path/to/trusted.model` | Separate ASE, PyTorch and MACE environment, CPU double precision, vacuum only |
| Direct DFT | `--dft 3` | Up to three MMFF representatives to ORCA, optionally with CPCM solvent |
| Sequential DFT | `--refine gfn2 --dft 3` | ORCA starts from the selected GFN2 geometries |
| Proxy ranking | `--refine gxtb --gxtb /path/to/xtb --dft 3 --dft-start source` | ORCA starts from the original geometry of each selected representative, after the intermediate stage has merged duplicates |

Solvents: water, methanol, acetonitrile, dmso, dmf, acetone, thf, dichloromethane, chloroform, toluene and hexane. All of them work with GFN2-xTB, ORCA and `--explicit`.

The last route is not identical to the M3 ranking experiment. That experiment retained every original source for scoring, including ones whose proxy geometries coalesced. There is no implicit mixing of vacuum proxy energies and solvent energies. A request to apply a solvent to MACE or g-xTB fails. Loads of MACE model files can execute Python code. Only use trusted weights trained for the relevant chemistry.

## Input and sampling

- Supply either `--smiles` or `--sdf` with a single 3D molecule, or `--xyz` with a metal complex. The following only applies to organic molecules. Supported elements are H, C, N, O, F, P, S, Cl, Br and I, subject to MMFF94 and backend coverage. The neutral closed-shell graph must be connected and fully specified for supported stereochemistry. Salts, radicals, unassigned stereocentres, ring cis/trans relations and E/Z bonds, stereocentres at trivalent phosphorus, isotopes, biaryls with three or more ortho substituents and cumulated double bonds are rejected. So are molecules with several diastereomers that RDKit cannot tell apart, for example with a stereocentre next to a 4-methylcyclohexylidene group. There is no general axial, helical or coordination stereo support.
- Optionally pass `--proposals-sdf` with a file of externally generated candidate geometries. This allows proposals from a flow model or another generator without adding a model-training dependency. Supply 3D records with explicit H, identical atom ordering, connectivity and bond orders. Candidates count toward `--attempts`. A supplied initial SDF uses the first attempt. External candidates follow, and the remaining attempts use the configured policy. Use the exported SDF as the atom-order template.
- With `--explore`, the geometry of an `--sdf` input is one of the first starts. The rest of this list describes the force-field route.
- A SMILES run begins with seeded ETKDGv3. The default energy policy makes a staggered draw on the pinned initial minimum with probability 0.2, samples a uniformly chosen eligible parent with probability 0.2 and chooses by exp(−ΔE/0.75) with probability 0.6. Local moves use independent Gaussian increments with 60° standard deviation before wrapping. Only parents within 3 kcal/mol of the best observed MMFF energy are eligible. This window does not delete representatives or impose a hard cutoff on promotion.
- Independent embedding precedes archive draws with probability `--embed-fraction`. The default is the share of flexible rings in the freedom of the molecule: the rotatable ring bonds less three per ring, but at least one for a ring that is not flat, against the torsions. Systems without usable torsions always re-embed. The torsions include terminal OH, SH and amine NH₂ groups and the two sides of internal triple bonds. Moves with `--explore` also invert amines, anilines and similar nitrogen atoms. They turn amide bonds, and double bonds with two equivalent branches such as a ring, by half a turn, and parts of a ring with eight or more atoms about the line through two of these. No minimum-count guarantee is made.
- The identity test uses rotations, graph symmetries, heavy atoms, polar H, an X–H angle guard and a pyramidal inversion check. The default RMSD threshold is 0.25 Å. With `--explore`, structures that differ by 0.5 kcal/mol or more are always different conformers, even if only the hydrogen atoms on carbon have moved. More than 2048 graph mappings fails explicitly. A conformer of an achiral molecule and its mirror image count as one, because they always have the same energy. `--no-merge-mirrors` lists both. Boltzmann weights at 298.15 K include the number of mirror images and symmetry-equivalent arrangements (`degeneracy`). Duplicate membership counts are search history.
- `--limit` caps intermediate promotions (default 20, zero for all). With `--explore` it only applies together with `--frequencies`, where it defaults to all. Within a capped stage, `--diversity` reserves a fraction of slots for farthest-first selection on atom-indexed internal distances. The default 0.2 rounds down, with at least one energy-selected source. Use zero for pure energy ranking. The diversity heuristic may select high-energy outliers.
- `--rescue N` reserves up to N independent pre-relaxation candidates at the first external stage, chosen without replacement from distinct valid raw geometries. This includes some starts that failed MMFF relaxation. It is an extra budget at an intermediate stage. For direct DFT it is part of the DFT cap and must leave a regular slot. Rescue defaults to zero because its benefit per promoted structure is not established. The number of eligible candidates can be smaller than the cap.

## Coverage-oriented direct branch

When missing a water-stabilized structure is costly, use the additive direct branch. A direct start sets absolute staggered torsions on the initial template and passes the resulting geometry straight to GFN2 without an intervening MMFF optimization. This tests a different starting basin. It does not merely widen the MMFF energy filter.

```bash
module load xtb/6.7.1
python -m PyConSolv.ensemble --smiles COCCO --attempts 48 --refine gfn2 \
    --limit 8 --direct-grid 27 --frequencies --solvent water --workers 4 \
    --output runs/methoxyethanol-coverage
```

Here, eight MMFF promotions remain available. Up to 27 additional GFN2 attempts cover the three-state combinations of the three active torsions. With more rotors, the budget samples without replacement from the 3^n tuples using the run seed. Invalid geometries use a slot. If all three options are requested, the first-stage upper bound is limit + rescue + direct-grid, with limit zero meaning all representatives. Only GFN2 supports the additional grid. Raw-grid and sampled-raw records both count as rescue attempts and the summary reports the grid subset. The DFT cap remains unchanged. DFT eligibility is shared across branches, so a small DFT cap can still filter out a direct hit.

Use this branch for coverage-oriented water work. It defaults to zero because it increases the number of calculations. The alternative random raw rescue route should not automatically replace a quarter of a small promotion budget. The validation panel found that substitution reduced average coverage. Neither route resolves ring changes by itself. See the [transfer pilot](m3-transfer.md).

## Results and resumption

The output directory must be new or match the existing manifest. Repeating the command resumes. Only the number of `--workers` may differ. A search that ran out of memory can, therefore, continue with fewer. Use a new directory for changed inputs, settings, code or executable digests. The run has a single-writer lock. Each optimization uses a fresh subdirectory, so partial calculations do not supply stale optimizer files.

| File | Contents |
| --- | --- |
| `manifest.json` | Requested settings, software versions, code, input, binary and model hashes as applicable |
| `molecule.json` | Atom indices, graph, rotor definitions and coordinate units |
| `records/*.json` | Atomic per-attempt checkpoints with checksums, lineage, elapsed time, coordinates or rejection reasons |
| `jobs/*/attempt-*/` | External input, argument vector, logs, native optimizer files. If a record contains `renumbered`, equivalent atoms had changed places, and its atoms have another order here |
| `summary.json` | Completion state, accepted and failed attempts, distinct representatives and rescue-only counts |
| `STAGE.json` and `STAGE.sdf` | Lowest-energy representative and member list for each class within a model |

`--workers` controls independent external jobs. Each gets one numerical thread, apart from ORCA jobs with `--dft-cores`. `--timeout` is the maximum seconds per external attempt. `--retries` allows fresh attempts on process errors and timeouts. These are also attempted again on resume. Structures that were calculated and rejected are not. The search with `--explore` instead repeats an xTB job that crashed or ran out of time once, and stops if more than a tenth of a batch still fails. The same command then continues after the last complete batch. A saddle point found by `--frequencies` is left along its lowest mode and optimized again. A stage with no valid output stops the run, preserving earlier stages. Inspect the failure list even if a run completes. Times summed across attempts do not give parallel wall time. Use local Linux scratch for large campaigns when WSL mount I/O dominates.

Optimized structures are candidate minima. ORCA and optional xTB `--frequencies` filter nonpositive projected vibrational frequencies. MMFF and MACE return optimization endpoints. For chemistry outside this panel, inspect bonding, protonation, stereochemistry and low modes, and validate the ranking independently. Differences between stages include solvent models and optimizer effects. Boltzmann weights use electronic energies only, with the implicit solvent if there is one.

## Python API

```python
from PyConSolv.ensemble import Options, run

result = run("runs/my-first-search", Options(smiles="COCCO", attempts=50))
print(result["final_sdf"])
```

See [M3 transfer protocol](m3-transfer.md) for conditional benchmarks and [sampling research](sampling.md) for earlier controls.

## Experimental generation and promotion

Use one BLAS thread for small models. With xTB available, run

```bash
module load xtb
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m PyConSolv.ensemble --smiles OCCOCCO --policy flow --attempts 100 \
  --adaptive --refine gfn2 --limit 10 --frequencies --output runs/flow-example
```

The flow is a CPU NumPy multilayer network with two 64-wide tanh layers, sine and cosine inputs, time and a periodic velocity field. Each of 500 Adam steps fits shortest wrapped displacements between independent uniform torus samples and uniformly drawn unique archive members. Sampling uses 32 Heun steps. Each batch stores its training IDs, seed, 32 sampled vectors in radians and cost in records/model-*.json. Summaries give model batch time separately from MMFF work. Resume reuses the draws. Deleting a batch requires deterministic regeneration on the same platform. The model learns discovery history. It provides no Boltzmann weights.

After the first third of attempts and at least three distinct classes, 40% of non-embedding draws target generated angles, 40% use physical local kicks and 20% restart on a staggered grid. Ring embeddings remain separate. Compare --policy mixture for 30° isotropic wrapped kicks from uniform stored poses, shuffled to destroy cross-torsion training dependence, and harmonic for regularized local MMFF curvature at up to four sampled centers. Harmonic draws require a stable center. The untrained energy policy remains the default. All proposals still require relaxation and geometric validation.

Adaptive promotion replaces first-stage diversity picking with batches of four then three until the limit. The score starts at relative MMFF energy, adds a locally averaged, median-centered energy residual clipped at ±3 kcal/mol and shrunk with one zero pseudo-observation, and subtracts a diversity bonus up to 1.5 kcal/mol. Features are pair distances on the identity atoms. Kernel width is 0.45 Å RMS distance difference. Invalid outcomes consume budget. The second stage, if requested, keeps its original ranking. Use a finite limit smaller than the archive. Selecting all bypasses adaptation. Raw rescue and direct grid cannot be combined with --adaptive.

For experiments see the comparisons with CREST for [organic molecules](m8-results.md) and for metal complexes ([first](m9-results.md), [second](m10-results.md)), the older [generator comparison](m4-benchmark.md), its [held-out results](m6-results.md) and [solvent, metals and reaction checks](refinement.md).

Two faster experimental policies learn marginal torsion distributions independently from the current archive. Both use a wrapped Gaussian of 30° standard deviation around each recorded angle and 5% uniform exploration per coordinate. The resample policy draws directly. The marginal policy uses the Fourier representation of the conditional flow matching velocity (12 harmonics, 24 Heun steps). Both discard joint correlations and can produce clashes. Test them with --policy marginal or --policy resample. See [the longer-chain study](m6-followup.md).
