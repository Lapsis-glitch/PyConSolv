# Optional refinement workflows

Run from the checkout with PYTHONPATH set to src, or install the wheel. The module command accepts a method, a JSON file whose keys are the corresponding Python function arguments except output, and --output DIRECTORY. Use fresh output directories after changing code, input, mapping or environment.

## Explicit solvent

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

Save as ethanol.json and run `python -m PyConSolv.refinement solvate ethanol.json --output runs/packed`. This requires a compatible neutral single-residue force field template with atom names in SDF order. Inspect the assigned template, net charge, box and contacts. Other force fields require validation. Automatic parameterization of unknown ligands and coarse-grained solvent mapping remain outside this path.

For already parameterized periodic systems use `python -m PyConSolv.refinement swarm box.json --output runs/replicas`. Supply system_xml (OpenMM XML path), positions_nm (all particles in simulation order) and solute (zero-based indices). The second example uses solvated villin from OpenMM. Supply a complete fixed-volume system without preexisting biases or thermostats. Each replica minimizes under solute restraints, draws independent velocities and runs Langevin dynamics at 1 fs per step. Restraints decrease from 1000 to 100 to 10 kJ/mol/nm², each for release steps, then go to zero for equilibration and production. Completed replica records store unwrapped solute coordinates in nm and full potential energy in kJ/mol every stride steps. Interruption restarts an incomplete replica. These smoke tests do not establish equilibration, sampling efficiency or populations.

## Metals

Use `python tools/m7_complexes.py` with the xTB module, followed by `python tools/m7_dft.py` with ORCA. For user input use `python -m PyConSolv.refinement metal job.json --output runs/complex`. Supply elements, poses (list of full geometries in Å), metal and donors (zero-based), geometry (tetrahedral, square-planar or octahedral), charge 0 and multiplicity 1. Solvent choices are gas, water and chloroform. Choose method gfn2 or orca. The latter runs r²SCAN-3c optimization and frequencies. Only use complexes independently known to be closed-shell singlets. The code checks electron parity and the supplied multiplicity. It cannot determine the spin ground state.

The first input defines the contact graph and donor labels. Geometric checks reject changed coordination, ambiguous ligand contacts, donor stereochemistry changes and cis/trans permutations. These heuristics may reject chelates and cannot verify oxidation state, hapticity or ligand stereochemistry. Each pose requires a positive vibrational spectrum. Inspect complexes.json for errors. Poses are supplied candidates and may be duplicates.

For ZnCl₂(NH₃)₂ and cis-Pd/PtCl₂(NH₃)₂, two starting rotations each in gas and ALPB water gave 3/12 passing GFN2 checks, all Zn. Imaginary modes rejected the others. In a separate follow-up with 0.055 Å Cartesian noise, 12/12 passed. These three complexes test the validator and reveal sensitivity to symmetry. They do not establish performance on transition-metal chemistry broadly.

## Saddle points and thermodynamics

`python tools/m7_saddle.py` uses ORCA on HOOH. The reoptimized trans saddle had one imaginary vibration near −303 cm⁻¹. A 0.02 Å RMS perturbation in the stable subspace returned to the saddle. Displacements along the unstable direction followed by independent optimizations led to two minima near ±111.37°. This is a torsional test, without a bond rearrangement, IRC or committor calculation.

The Python function refinement.saddle.read_modes requires a full unweighted ORCA-format Hessian, including $atoms in bohr and $hessian in Eh/bohr². The same layout is written by PyConSolv's PySCF backend. Provide the exact indexed geometry in Å and atom map. Reject regional blocks. The example uses the frequency geometry after checking the centered optimizer result. saddle_guesses projects out rigid modes and excludes the single negative mode. Verify the mode character, reoptimize and repeat endpoint tests for each new channel.

refinement.umbrella.profile implements periodic harmonic umbrella MBAR for already equilibrated, decorrelated windows on the same physical surface. Inputs use radians and reduced force constants in kBT/rad². It checks overlap connectivity and effective sample size, returning NaN for unsampled bins. Its test uses synthetic biased samples of a flat periodic potential. Check independent replicas, orthogonal solvent variables, hysteresis and uncertainty before quantitative use. Never use discovery counts or short seeded swarms directly as equilibrium samples.

For the best perturbed zinc gas-phase candidate the independent ORCA r²SCAN-3c reoptimization preserved the tetrahedral assignment with lowest vibrational frequency 84.88 cm⁻¹. This is one geometry check. There was no DFT ensemble ranking or spin comparison.
