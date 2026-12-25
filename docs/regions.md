# Choosing QM regions for multiple metal sites

Two distant sites can share a molecule while the middle of the linker stays in the MM model. Preview the cuts and decide whether the electronic states can be treated independently before starting the expensive calculations. A long conjugated bridge or magnetic coupling can justify a joint model even when the geometric selections are disjoint.

## Try the platinum dimer

The [50-atom fixture](../tests/Testfiles/diplatinum.xyz) has two square-planar Pt(II) centers connected by decane-1,10-diamine. Each Pt also binds one ammine and two chloride ligands. The coordinates are idealized. From the repository root, copy the file to a working directory and preview two radii.

```sh
mkdir -p pt-example
cp tests/Testfiles/diplatinum.xyz pt-example/
cd pt-example
pyconsolv diplatinum.xyz --plan-regions -r 4
pyconsolv diplatinum.xyz --plan-regions -r 8
```

All atom IDs in the editor and JSON start at **1** on the first coordinate row of the original XYZ. The atom count and comment are excluded.

| Radius | QM models | Boundary bonds, retained atom first | Atoms remaining in MM |
| --- | --- | --- | --- |
| 4 Å | Pt 37 and Pt 44 each have 13 original atoms and one H cap | 4–7 and 31–28 | 7 through 30 |
| 8 Å | One model with all 50 atoms | None | None |

The second calculation includes the complete bridge. Putting both Pt IDs in one group at 4 Å instead gives **one job with two disconnected capped fragments**. If the bridge participates in electronic coupling, include the relevant bridge atoms explicitly or enlarge the radius.

![The two platinum sites and their cuts at a radius of 4 Å](diplatinum-regions.png)

The diagram omits hydrogens for clarity. See [supported QM engines](backends.md) for ORCA and PySCF options.

## Edit in 3D

On a machine with an interactive Matplotlib backend and a display, run the editor. To adjust an existing job, add `--config existing.json`. The output retains the other settings in that file.

```sh
pyconsolv diplatinum.xyz --edit-regions job.json -r 4
pyconsolv diplatinum.xyz --plan-regions --config job.json
```

- Drag the model to rotate it. In **Inspect**, click a metal to select its group or another atom to read its ID. **Atom labels** toggles all labels. **Focus** switches between the active model and the full structure.
- Blue marks the active QM model, green marks other QM models and gray marks MM atoms. Metals are orange. Pink crosses show the added H caps.
- Edit the radius in ångströms and press Enter. **Include**, **Exclude** and **Clear edit** change the override for the clicked atom in the selected group. Clearing an override restores automatic selection.
- To couple two sites, select the first metal, choose **Group**, then click the second metal. Both radii must match. If either group has chemistry settings, combine the groups in JSON and specify chemistry for the combined model.
- **Undo** restores the previous edit. **Save JSON** writes the groups and closes the window. Closing the window directly discards the edits.

## Configure without a display

The following `job.json` defines two neutral singlet models for the 4 Å example. The top-level AMBER charge map covers the entire complex. A group can override the default radius, method, basis, dispersion, charge, multiplicity and fragment charges. Regional charge and multiplicity refer to the **capped model**. Check the spin state and fragment assignments for each job.

```json
{
  "fragment_charges": {"PT": 2, "M2": 2, "C": 0, "D": -1, "E": -1, "F": 0, "G": -1, "H": -1, "I": 0},
  "regions": [
    {
      "metals": [37],
      "radius": 4,
      "charge": 0,
      "multiplicity": 1,
      "fragment_charges": {"PT": 2, "B": 0, "C": -1, "D": -1, "E": 0}
    },
    {
      "metals": [44],
      "radius": 4,
      "charge": 0,
      "multiplicity": 1,
      "fragment_charges": {"PT": 2, "B": 0, "C": -1, "D": -1, "E": 0}
    }
  ]
}
```

For example, adding `"include": [7]` to the first group moves its cut to 7–10 and retains the two hydrogens attached to atom 7. At 5 Å, `"exclude": [7]` moves the cut back to 4–7. Recheck charge assignments after changing a selection.

The [complete AMBER example](diplatinum.json) includes the full charge map. The preview writes capped XYZ files and `regions/preview/plan.json`. Its `original_ids` arrays give one original atom ID per model row and `null` for each link hydrogen. The `cuts` pairs are ordered from retained to omitted atom. The latest plan lists the active files.

Use `--plan-regions` to review the geometry. For a run with `--independent`, supply the full-system job settings as well as the per-model settings. The optional [regional RESP and electrostatic embedding](charges.md) workflow needs mapped MM charges when the linker is outside the regional fits.

## How selections are resolved

Each metal starts in a separate group unless specified together in a `metals` list. A metal can appear in at most one explicit group. The planner selects heavy atoms within the radius of any metal in the group. It preserves directly coordinated atoms and their bonded neighbors, rings of up to ten atoms, attached hydrogens and atoms that would receive two cuts. Double bonds stay whole, and so do end atoms such as the oxygen atom of C=O or the fluorine atoms of CF₃, which cost no more than a cap. Next to a donor, the planner also avoids caps that change the GAFF type of an atom, for example S–H in place of S–C, because MCPB.py lists the angles at the metal by these types. Excluding a required atom raises an error.

The end of a long ligand can be close to the metal although the chain to it is not. Such parts would be separate molecules in the model, at which MCPB.py stops, so the planner leaves them out unless you include one of their atoms.

Models merge if they overlap, have a direct bond between them or would cap the same external atom. The planner repeats this check after each merge. Use a single explicit group and supply combined chemistry settings if separately configured groups merge. Inspect the inferred connectivity and avoid cuts through delocalized groups or chemically important interactions. Distance-based bond detection cannot establish electronic independence.

For scripting, `PyConSolv.misc.regions.plan_regions(path, radius=4.0, groups=None)` accepts the same one-based group specifications. Its returned Python indices are zero-based. Each model lists retained atoms in input order followed by one `None` per cap in boundary order. The `boundary` pairs identify the retained and external original atoms. The `group_ids` list refers to positions in the supplied groups list.

## Running and restarting

```sh
pyconsolv diplatinum.xyz --independent --config ../docs/diplatinum.json --workers 2 --cpu 4
```

Each capped model requires a charge and multiplicity. For a common default, pass `--fragment-charge` and `--fragment-multiplicity`. Each group can override these defaults and the command-line method, basis and dispersion. AMBER requires a separate integer residue map per capped model and one for the full input. CHARMM uses the full ligand topology for all CGenFF assignments. Independent jobs support built-in solvents for AMBER and Water for CHARMM.

Site outputs live under `regions/site-001/regional`, `regions/site-002/regional` and so on. The zero-based `order.json` maps each reordered QM row back to its capped XYZ row. The full-system AMBER or CHARMM assembly maps these rows into the final topology and discards cap atoms. Check the [scheduler, retry and cache details](jobs.md) before submitting large calculations.

A restart is refused if the chemistry, the options or the programs have changed, and the message names what is different. The programs only count until the topology is written. You can, therefore, load Amber for the equilibration later, although this changes `AMBERHOME`.

MCPB.py writes a force constant of zero where the Hessian of a region gives a negative one, for example for the angle between iodide and a chelating ligand at copper(I). The workflow then stops before the calculation of the full structure and names the region and the term. Enlarge this region or check its geometry. The other regions are kept. A job without regions prints a warning instead and goes on. Nothing holds such an angle in a simulation. Many zeros do no harm, because other terms hold the same atoms. They are common for ligands bound through neighbouring atoms, such as cyclopentadienyl. PyConSolv estimates from all bonds, angles and torsions of the molecule how far each angle without a constant can move at room temperature, and only names those that can move by more than 12°.

`parmchk2` also writes zeros, for ligand terms that GAFF does not know. It sees each ligand without its metal, so the carbon atom of an alkylidene, for example, has no parameters for its angle to hydrogen. PyConSolv names these terms in red when it writes the ligand files, in all AMBER jobs and also without regions. In a job without regions, add values to the named FRCMOD file in `MCPB_setup`, write `multiwfn` into `pyconsolv.restart` and repeat the command. This rebuilds the topology with your values. Otherwise, check the terms in every simulation. Antechamber does not see the metal either. It gives an alkyl carbon at a metal, Si, As or Se the type of a planar carbon, so methyl groups there become about 5° too flat.

PyConSolv recognizes bonds to a metal by a table of radii, which is too short for some of them, such as W–P or Re–C. MCPB.py adds bonds to N, O, S and halogens within 2.8 Å itself, but none to C, P, B, Si or As. It also counts Si, As, Se and heavier elements as metals. PyConSolv, therefore, removes the bonds that MCPB.py makes between Si, As or Se and atoms that are only bound to one of their neighbours. A ligand without any recognized bond gets the likely ones, and PyConSolv names them. The same holds for two metals that no ligand holds together, as in Mn₂(CO)₁₀, and for metals that are only bridged by hydrides. If ligands hold them, as in Rh₂(OAc)₄, PyConSolv only names the possible bond. An atom that is only near the metal because it lies between two donors, such as the carbon atom of a chelating carboxylate, gets no bond. If a ligand has some bonds, but seems to lack others, as can happen with cyclopentadienyl, PyConSolv only names these, together with lines for `MCPB_setup/metalConnections`. The message is red if nothing else will hold the atoms. In a job without regions, append these lines, write `multiwfn` into `pyconsolv.restart` and repeat the command. With `--fragment`, do this in both folders that the two messages name. MCPB.py then makes the bonds and takes their force constants from the finished QM calculation. With CHARMM36, you cannot add bonds later, so PyConSolv adds all likely ones itself and names them. It only prints a warning in red for weaker contacts, such as those to a counterion.

LEaP makes at most eight bonds per atom and drops all further ones without an error, which can leave a whole ligand unbound. Complexes with cyclopentadienyl or arene ligands often have more than eight. PyConSolv then leaves out bonds to ring atoms between two bound ones and names them. The neighbours hold these atoms in place. LEaP also makes only one bond per hydrogen atom, so a bridging hydride stays bound to the closer metal only. If the complex would then fall apart, the job stops and tells you how to bind the metals to each other. A few complexes, mostly of lanthanides, have more than eight bonds to separate donors. PyConSolv names them in red before the QM calculations, and the job later stops at LEaP instead of returning a topology that lacks a ligand.

Some AMBER jobs can only fail after the QM calculations. PyConSolv warns you before they start. GAFF has no parameters for boron, so Antechamber stops at a ligand with boron. MCPB.py stops at any molecule that is not bound to a metal after the optimization, such as solvent from a crystal structure, so remove these from the input. It has names for only 36 atoms bound to metals, which clusters with many silyl or arsine groups can exceed. A CHARMM36 job with an element that counts as a metal but has no nonbonded parameters, such as Si, As or Se, does not start at all.

Repeat the command in the same directory to resume. After full assembly starts, keep the same structure, region definitions, program versions, force field and calculation options. Use a clean directory for changed chemistry. One controller owns a job directory at a time.
