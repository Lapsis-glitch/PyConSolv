# Optional refinement workflows

Run from the checkout with PYTHONPATH set to src, or install the wheel. The module command accepts a method, a JSON file whose keys are the corresponding Python function arguments except output, and --output DIRECTORY. Use fresh output directories after changing code, input, mapping or environment.

## Populations in explicit solvent

How often does each conformer occur in solution? This stage answers that with a simulation. The search calls it with `--explicit NS` ([example](ensemble.md#populations-in-explicit-solvent)). For an SDF file of conformers you already have, save

```json
{
  "sdf": "runs/glycol/search.sdf",
  "solvent": "water",
  "nanoseconds": 8,
  "workers": 16,
  "python": "/path/to/python-with-openmm"
}
```

as glycol.json and run `python -m PyConSolv.refinement populations glycol.json --output runs/glycol-water`. The other arguments are `groups` (default 3), `temperature` (298.15 K), `hottest` (900 K), `seed` and `platform`. The conformers of the file are first optimized with GFN2 in the implicit form of the solvent, to compare them with those of the simulation. `xtb` gives the path of the executable and `timeout` the limit for one xTB process (600 s). `"method": null` skips this and the optimization of frames described below.

You need AmberTools (`antechamber`, `parmchk2`, `tleap`) on `PATH`, OpenMM 8 and xTB. OpenMM may live in another environment, which `python` or `--openmm-python` names. Use a GPU. On an RTX 5080, triethylene glycol in water (37,000 atoms) runs at about 500 ns per day, so that 8 ns take 25 minutes. A chain with 12 torsions (71,000 atoms) runs at 300 ns per day.

**Method.** The solute gets GAFF2 parameters with AM1-BCC charges averaged over five conformers. Water is TIP3P, the other solvents use GAFF2 as well. One periodic box holds 27 copies of the solute. A weak restraint keeps each copy in its own cell. The cells are large enough to leave 1 nm between fully extended neighbours. The copies form three independent groups. In each group, three copies are normal and six have their torsions, charges and Lennard-Jones terms scaled down in steps, to the equivalent of 900 K. Every picosecond half of the neighbouring steps try to exchange their structures (REST2), so that a normal copy regularly receives a structure that has crossed high barriers. Double bonds are never softened, and the analysis stops if the configuration differs from that of the conformers. The first group starts from the lowest conformers of the search, the other two from random structures.

**Conformers.** The simulation and the search use different energy models. A conformer that is common in solution can lie above the energy window of the search, and the torsion angles of its minimum can differ. Therefore, frames of the normal copies are optimized with the method of the search, and each frame counts for the minimum that it reaches. The frames come in batches of 2,000. No more follow once the conformers that are still unknown hold an estimated 5% of the population or less, or after 10,000 frames. Minima with the same arrangement of the heavy atoms are one conformer, whatever the directions of their O–H, N–H and S–H bonds. Mirror images are one conformer, too. A batch takes about 14 CPU minutes for molecules with 7 to 12 torsions if tblite is installed. Without it, xTB has to start for every gradient, which is several times slower.

**Results.** `explicit.sdf` lists the conformers from most to least populated, with `population`, `error`, the energy in the model of the search (`relative_kcal_mol`) and the weight that this model gave them (`implicit_weight`). `geometry` says where a conformer comes from: `search`, or `simulation` if the search did not have it. `error` is one standard error. With the three groups of the default, a 95% interval reaches about four errors in both directions. In `explicit.json`, `covered` is the population that the search already had, and `unseen` lists its conformers that no frame reached.

`--frames N` (or `"frames": N`) limits the number of frames that are optimized. This matters for large molecules, whose GFN2 optimizations take minutes. With 0, no frame is optimized.

If the search used ORCA without GFN2, or with `--frames 0`, every state (see below) with at least 0.1% counts as a conformer. If the search had none in this state, the geometry is a typical frame with bonds and angles relaxed. `explicit.json` lists the rarer states without a geometry.

**Convergence.** Look at these numbers in `explicit.json`. The search repeats them in `summary.json`. They refer to states, which are combinations of torsion wells of the heavy atoms and rings. The wells come from the simulation itself, so two runs can divide the same structures into different states. A well that holds less than 0.5% of a torsion is not resolved and belongs to its neighbour. Symmetry-equivalent and mirror-image combinations count as one.

- `largest_group_difference` compares the groups, which started from different structures. It is the largest difference in the population of one state. Extend the run while it is large. In a test with [a molybdenum catalyst](m9-results.md#molybdenum-catalyst-for-olefin-metathesis), it was 18% after 10 ns, and the result differed by 22% from that of another run. After 30 ns, it was 5%, and the two runs differed by 4%.
- `group_distance` is the population that would have to move to make two groups equal. With hundreds of states, statistical noise makes up a large part of it.
- `largest_torsion_difference` compares the groups for each torsion on its own. In a molecule with many side chains, every combination of wells is rare, and the groups have few of them in common even after a long run. This number shows whether at least the single torsions have converged. `torsions` lists the wells of each torsion with their mean angles and their shares in all groups together and in each one. The indices under `atoms` start at zero.
- `round_trips` counts the returns from the hottest to a normal level and should be well above 100. A high number alone does not prove convergence. For [methylcobalamin](m9-results.md#methylcobalamin), the groups still differed after 238 returns. A lower `hottest` gave four times as many in the same time, but the groups did not agree better.
- `closest_copies` is the smallest distance in Å between two copies, or a lower limit for it above 10 Å. Below 4 Å they touched, and the result should not be used.

To continue a run, repeat the command with a longer time. A finished simulation can also be analysed again, even with a newer version of the program, by repeating the same command. The first 20% of the simulation are not used.

**Limits.** The populations are those of GAFF2 in this solvent. At 298 K, GAFF2 gives a density within 3% of experiment for seven of the ten organic solvents, but 8 to 9% too low for methanol, dichloromethane and acetonitrile. A flexible molecule can have hundreds of conformers, so that each one has a small population with a large relative error. The optimized frames do not contain all of the rare ones. `missing` estimates their total population. Neutral molecules with H, C, N, O, F, P, S, Cl, Br and I only, apart from metal complexes with a topology.

**Checks.** Ethylene glycol in water is 65.3 ± 1.1% gauche after 8 ns of this simulation. In 27 ordinary simulations of 6 ns each, it is 65.3 ± 2.6%. For triethylene glycol in water, two independent runs of 8 ns found 461 states, whose populations differ by at most 0.8 percentage points. The correlation is 0.95 for those above 0.5%.

### Metal complexes in explicit solvent

A complex needs an AMBER topology of the solute alone, because GAFF2 has no parameters for metals. The `pyconsolv` command writes one as `MCPB_setup/LIG_dry.prmtop`. Pass it with `--topology`, or as `topology` in the JSON file together with `xyz` in place of `sdf`:

```json
{
  "xyz": "runs/complex/search.xyz",
  "topology": "MCPB_setup/LIG_dry.prmtop",
  "solvent": "chloroform",
  "nanoseconds": 10,
  "workers": 16,
  "python": "/path/to/python-with-openmm"
}
```

If the search used `--no-new-bonds`, add `"new_bonds": false`. The atoms of the two files can be in a different order. They are matched by their bonds, and equivalent donors by the angles at the metal. The run stops if the bonds or the charge differ, for example because the topology lacks a bond to the metal, or if the topology fits none of the conformers at the metal.

- **The topology knows one arrangement of the donors.** Metals with two, three, five or more than six donors can have conformers with several. The angles at the donor atoms can differ, too, for example Mo–O–S for a triflate. The topology has stiff terms for all of them. The simulation, therefore, starts only from structures whose angles at the metal and at its donors agree with the topology within 35°. All other conformers are listed under `misfits` in `explicit.json`. Their populations are not known, and a population of zero says nothing about them. To include them, make a topology for each arrangement and simulate each on its own. The populations of the two simulations cannot be compared.
- The topology keeps the metal bound to its donors. AMBER topologies from MCPB.py have no torsion terms at the metal, so nothing would keep an alkylidene in its syn or anti form. The simulation lets such a ligand turn as far as it does in the conformers of the search and, where these are equivalent, in their mirror images. Beyond that, a harmonic term of 130 kJ/mol/rad² holds it, about as stiff as the double bond. With a single conformer, the ligand stays near its angle there. Imido ligands are not held, because they have no such forms.
- **Check the main conformers with DFT.** MCPB.py sets the torsion terms at the metal to zero, so only non-bonded forces decide how a ligand turns about its bond to the metal. For [a molybdenum catalyst](m9-results.md#molybdenum-catalyst-for-olefin-metathesis), this was wrong by 4 to 8 kcal/mol. The conformer that DFT puts lowest had only 4% of the population. The program names the bonds about which a ligand can turn without such a term, and `without_torsion_terms` in `explicit.json` lists them. If there are any, optimize the first structures in `explicit.xyz` with DFT in the same solvent, for example with r²SCAN-3c and CPCM, and compare their energies before you use the populations. For ligands with a rigid bond to the metal, such as phenanthroline, this is not necessary.
- **The topology favours the conformer that it was made from.** Lengths, angles and force constants at the metal come from one optimized geometry. If ligands bend differently at the metal in another conformer, the simulation makes it too rare.
- **The program corrects bond lengths at the metal.** MCPB.py takes them from the QM geometry. In a simulation, the non-bonded forces between the ligands pull on these bonds, too. In [W(CO)₅(PMe₃)], this made the W–P bond 0.36 Å too short. During the equilibration, the program, therefore, shifts the equilibrium lengths until the mean lengths in solution are those in the topology. `metal_bonds` in `explicit.json` lists the lengths in the topology and in the simulation, and the equilibrium lengths that were used. The program names every bond that still differs by more than 0.1 Å. If you have corrected the equilibrium lengths in a topology yourself, set `"correct_lengths": false` in the JSON file. Angles are not corrected.
- Equivalent atoms get the mean of their charges. The pipeline fits charges to one conformer, where the three methyl groups of a *tert*-butyl group, for example, can differ by 0.17 e. Donors keep their own charges, because each has its own place at the metal. `charge_change` in `explicit/job.json` is the largest change.
- Only neutral complexes are supported.
- [Three examples](m9-results.md#three-complexes-from-the-literature) show what such a simulation gives and where it ends: a molybdenum catalyst, a copper complex of a calixarene with 252 atoms, and methylcobalamin in water.

## Short trajectories from packed boxes

```bash
module load xtb
python tools/m7_solvate.py
python tools/m7_swarm.py
```

With OpenMM installed, the first example searches explicit-H ethanol with MMFF, refines it in GFN2/ALPB water, takes two ranked structures, packs separate periodic CHARMM36/TIP3P boxes and runs two replicas of each. The equivalent second step for one rank uses

```json
{
  "sdf": "runs/m7/ethanol/search/gfn2.sdf",
  "rank": 1,
  "residue": "ETOH",
  "atom_names": ["C2","C1","O1","H21","H22","H23","H11","H12","HO1"],
  "seed": 931,
  "replicas": 2,
  "release": 20,
  "equilibration": 100,
  "blocks": 4,
  "stride": 50
}
```

Save as ethanol.json and run `python -m PyConSolv.refinement solvate ethanol.json --output runs/packed`. This requires a compatible neutral single-residue force field template with atom names in SDF order. Inspect the assigned template, net charge, box and contacts. Other force fields require validation. An interrupted run resumes from its stored box. This path needs a template for each molecule and its short trajectories cannot measure populations. Use the stage above for that.

For already parameterized periodic systems use `python -m PyConSolv.refinement swarm box.json --output runs/replicas`. Supply system_xml (OpenMM XML path), positions_nm (all particles in simulation order) and solute (zero-based indices). The second example uses solvated villin from OpenMM. Supply a complete fixed-volume system without preexisting biases or thermostats. Each replica minimizes under solute restraints, draws independent velocities and runs Langevin dynamics at 1 fs per step. Restraints decrease from 1000 to 100 to 10 kJ/mol/nm², each for release steps, then go to zero for equilibration and production. The friction is 10/ps until production starts and 1/ps from then on. Completed replica records store unwrapped solute coordinates in nm and full potential energy in kJ/mol every stride steps. Each frame has the instantaneous temperature. Interruption restarts an incomplete replica. An unstable replica is recorded as an error and does not affect the others. These smoke tests do not establish equilibration, sampling efficiency or populations.

## Metals

Use `python tools/m7_complexes.py` with the xTB module, followed by `python tools/m7_dft.py` with ORCA. For user input use `python -m PyConSolv.refinement metal job.json --output runs/complex`. Supply elements, poses (list of full geometries in Å), metal and donors (zero-based), geometry (tetrahedral, square-planar or octahedral), charge 0 and multiplicity 1. Solvent choices are gas, water and chloroform. Choose method gfn2 or orca. The latter runs r²SCAN-3c optimization and frequencies. Only use complexes independently known to be closed-shell singlets. The code checks electron parity and the supplied multiplicity. It cannot determine the spin ground state.

The first input defines the contact graph and donor labels. Geometric checks reject changed coordination, ambiguous ligand contacts, donor stereochemistry changes and cis/trans permutations. These heuristics may reject chelates and cannot verify oxidation state, hapticity or ligand stereochemistry. Each pose requires a positive vibrational spectrum. Inspect complexes.json for errors. Poses are supplied candidates and may be duplicates.

For ZnCl₂(NH₃)₂ and cis-Pd/PtCl₂(NH₃)₂, two starting rotations each in gas and ALPB water gave 3/12 passing GFN2 checks, all Zn. Imaginary modes rejected the others. In a separate follow-up with 0.055 Å Cartesian noise, 12/12 passed. These three complexes test the validator and reveal sensitivity to symmetry. They do not establish performance on transition-metal chemistry broadly.

## Saddle points and thermodynamics

`python tools/m7_saddle.py` uses ORCA on HOOH. The reoptimized trans saddle had one imaginary vibration near −303 cm⁻¹. A 0.02 Å RMS perturbation in the stable subspace returned to the saddle. Displacements along the unstable direction followed by independent optimizations led to two minima near ±111.37°. This is a torsional test, without a bond rearrangement, IRC or committor calculation.

The Python function refinement.saddle.read_modes requires a full unweighted ORCA-format Hessian, including $atoms in bohr and $hessian in Eh/bohr². The same layout is written by PyConSolv's PySCF backend. Provide the exact indexed geometry in Å and atom map. Reject regional blocks. The example uses the frequency geometry after checking the centered optimizer result. saddle_guesses projects out rigid modes and excludes the single negative mode. Verify the mode character, reoptimize and repeat endpoint tests for each new channel.

refinement.umbrella.profile implements periodic harmonic umbrella MBAR for already equilibrated, decorrelated windows on the same physical surface. Inputs use radians and reduced force constants in kBT/rad². It checks overlap connectivity and effective sample size, returning NaN for unsampled bins. Its test uses synthetic biased samples of a flat periodic potential. Check independent replicas, orthogonal solvent variables, hysteresis and uncertainty before quantitative use. Never use discovery counts or short seeded swarms directly as equilibrium samples.

For the best perturbed zinc gas-phase candidate the independent ORCA r²SCAN-3c reoptimization preserved the tetrahedral assignment with lowest vibrational frequency 84.88 cm⁻¹. This is one geometry check. There was no DFT ensemble ranking or spin comparison.
