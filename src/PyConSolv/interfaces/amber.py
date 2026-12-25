import os
import re
import shutil
import subprocess
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components

from .parmed import Parmed
from ..misc.inputparser import (DONORS, METALS, MOST_BONDS, MOST_NAMES, REACH, missing_bonds, neighbours,
                                surplus)
from ..misc.tleapAdderInterface import TleapAdder
from ..utils.colorgen import Color


def warn_unknown(frcmod):
    """Name the terms for which parmchk2 found no parameters. It marks them with ATTN and writes zeros."""
    frcmod = Path(frcmod)
    lines = [line for line in frcmod.read_text().splitlines() if 'ATTN' in line] if frcmod.is_file() else []
    if lines:
        terms = ', '.join(re.match(r'\s*\S+(\s*-\s*\S+)*', line)[0].strip() for line in lines)
        print(Color.RED + f'parmchk2 has no parameters for {terms} and wrote zeros to {frcmod.resolve()}, so nothing '
              'holds these terms. Add values to this file, or check the terms in every simulation.' + Color.END)


def md_programs(cpus):
    """The program for the equilibration, and the one for steps that the GPU code refuses.

    Without the GPU code, the CPU code does all steps. If both are missing, the first stays pmemd.cuda.
    """
    # Only pmemd.MPI shares the work. mpirun with pmemd starts copies that all write the same files.
    parallel = cpus > 1 and shutil.which('pmemd.MPI')
    cpu = f'mpirun -np {cpus} pmemd.MPI' if parallel else 'pmemd'
    return cpu if (parallel or shutil.which('pmemd')) and not shutil.which('pmemd.cuda') else 'pmemd.cuda', cpu


def warn_md(engine):
    """Say before the QM calculations if the MD program is missing. The equilibration needs it after them."""
    names = {'amber': ('pmemd.cuda', 'pmemd', 'pmemd.MPI'), 'gromacs': ('gmx', 'gmx_mpi')}.get(engine, ())
    if names and not any(map(shutil.which, names)):
        print(Color.RED + f'No MD program of {engine.upper()} is on PATH ({", ".join(names)}). The parameters do not '
              'need it, but the equilibration after them will fail. You can then make it available and run the same '
              'command again, which continues at this step.' + Color.END)


def _linked(directory):
    """Pairs of PDB serials between which MCPB.py has made a bond to a metal."""
    rows = [line.split() for line in (Path(directory) / 'LIG_standard.fingerprint').read_text().splitlines()]
    return {tuple(sorted(int(field.split('-')[0]) for field in row[1:3])) for row in rows if row[:1] == ['LINK']}


def _requested(directory):
    """Pairs of PDB serials between which PyConSolv or the user wants a bond to a metal."""
    file = Path(directory) / 'metalConnections'
    rows = [line.split() for line in file.read_text().splitlines()] if file.is_file() else []
    return {tuple(sorted((int(row[0]) + 1, int(row[2]) + 1))) for row in rows if row}


def unique_links(directory):
    """List each bond to a metal once, and no false ones of silicon, arsenic and selenium.

    MCPB.py writes many of them twice. If two atoms that it counts as metals are bound to each other, it also
    writes a bond from one of them to itself, and then divides by zero in its next step. It counts Si, As and
    Se as metals and binds every N, O, S and halogen atom within 2.8 angstrom to them. Many of these are only
    bound to one of their neighbours. Such atoms get their own type back.
    """
    from ..ensemble.complexes import RULES, connect

    file, seen, atoms, links = Path(directory) / 'LIG_standard.fingerprint', set(), [], []
    for line in file.read_text().splitlines():
        if not line.startswith('LINK'):
            atoms.append(line)
            continue
        pair = tuple(sorted(int(field.split('-')[0]) for field in line.split()[1:3]))
        if pair[0] != pair[1] and pair not in seen:
            seen.add(pair)
            links.append((pair, line))
    kind = {int(fields[1]): fields[2] for fields in map(str.split, atoms)}
    covalent = {serial for serial, name in kind.items() if name in METALS and name.capitalize() in RULES}
    if covalent.intersection(serial for pair in seen for serial in pair):
        _, _, elements, x = read_solute(directory)
        real = {(i + 1, j + 1) for i, j in connect(elements, x)} | _requested(directory)
        links = [(pair, line) for pair, line in links if pair in real or not covalent.intersection(pair)]
        lost = {serial for pair in seen for serial in pair} - {serial for pair, _ in links for serial in pair}
        for n, line in enumerate(atoms):
            serial = int(line.split()[1])
            if serial in lost and kind[serial] not in METALS:
                atoms[n] = f'{line.split("->")[0]}-> {kind[serial]:<2}'
    file.write_text(''.join(line + '\n' for line in (*atoms, *(line for _, line in links))))


def read_solute(directory):
    """Name, residue number, element and coordinates of each atom, in the order of MCPB.py and LEaP."""
    rows = [line for line in (Path(directory) / 'Full_PDB.pdb').read_text().splitlines()
            if line.startswith('HETATM')]
    x = np.array([[float(row[k:k + 8]) for k in (30, 38, 46)] for row in rows])
    return [row[12:16].strip() for row in rows], [int(row[22:26]) for row in rows], [
        row[76:78].strip().capitalize() for row in rows], x


def _named(names, x, pairs):
    return ', '.join(f'{names[i]}-{names[j]} ({np.linalg.norm(x[i] - x[j]):.2f} A)' for i, j in pairs)


def _how_to_bind(directory, names, pairs):
    """How the user can add bonds to a metal, given as pairs of zero-based PDB indices."""
    job, directory = Path(directory).resolve().parent, Path(directory)
    if job.name == 'regional' or (job / 'regions').is_dir():
        return 'PyConSolv cannot add bonds in a job with --independent.'
    both = job.name == 'substructure' or (job / 'substructure').is_dir()
    return (f'append the lines below to {job / directory.name}/metalConnections, write multiwfn into '
            f'{job}/pyconsolv.restart and repeat the command.'
            + ' With --fragment, do this for the capped model and for the full structure.' * both
            + ''.join(f'\n{m} @{names[i]} {i}' for m, i in pairs))


def _molecules(size, pairs):
    """The number of molecules with these bonds, and the one that each atom belongs to."""
    graph = np.zeros((size, size), dtype=bool)
    for i, j in pairs:
        graph[i, j] = True
    return connected_components(graph, directed=False)


def warn_unbound(directory):
    """Name the atoms next to a metal to which MCPB.py has made no bond.

    It only adds bonds to N, O, S and halogens to those that PyConSolv recognizes.
    """
    from ..ensemble.complexes import RULES

    directory = Path(directory)
    names, _, elements, x = read_solute(directory)
    bonds = [(a - 1, b - 1) for a, b in _linked(directory)]
    found, near = [*missing_bonds(elements, x, bonds)], neighbours(elements, x)
    for metal in {m for m, _ in found}:
        bound = {i for pair in [*bonds, *found] if metal in pair for i in pair} - {metal}
        out = surplus({i: np.linalg.norm(x[metal] - x[i]) for i in bound}, near)
        # LEaP has no room for the bonds in out, and make_room would remove them again.
        found = [(m, i) for m, i in found if m != metal or out is not None and i not in out]
    metals = [(m, i) for m, i in found if elements[i] not in RULES]
    linked = {frozenset(pair) for pair in bonds}
    beside = [(m, i) for m, i in found if (m, i) not in metals and any(frozenset((m, j)) in linked for j in near[i])]
    for pairs, color, text, condition in (
            ([pair for pair in found if pair not in metals and pair not in beside], Color.RED,
             'MCPB.py has made no bond for {}, so nothing will hold these atoms in a simulation.', 'If they are bound'),
            (beside, Color.YELLOW, 'There is no bond for {}, but neighbours of these atoms are bound to the metal.',
             'If you want one'),
            (metals, Color.YELLOW, 'There is no bond for {}, because ligands hold these metals together.',
             'If you want one')):
        if pairs:
            advice = _how_to_bind(directory, names, pairs)
            advice = advice if advice.startswith('PyConSolv') else f'{condition}, {advice}'
            print(color + f'{text.format(_named(names, x, pairs))} {advice}' + Color.END)


def _crowded(name, number):
    return (f'{name} has {number} bonds, but LEaP makes at most {MOST_BONDS} per atom and would drop the others '
            'without an error. PyConSolv cannot build an AMBER topology for it.')


def warn_early(xyz, name):
    """Name what would stop an AMBER job only after the QM calculations. name is that of the XYZ file."""
    from ..ensemble.complexes import RULES

    if 'B' in xyz.atoms:
        print(Color.RED + 'GAFF has no parameters for boron. Antechamber will stop at this ligand after the QM '
              'calculations.' + Color.END)
    near = neighbours(xyz.atoms, xyz.coords)
    bonds = {tuple(sorted((int(first), int(last)))) for first, _, last in map(str.split, xyz.metalBonds)}
    centres = [i for i, atom in enumerate(xyz.atoms) if xyz.isMetal(atom)]
    # MCPB.py finds these bonds itself. It is asked for all others.
    known = {(m, i) for m in centres for i, atom in enumerate(xyz.atoms) if atom in DONORS and xyz.Dmat[m, i] <= REACH}
    links = bonds | {(m, i) for m, i in known if xyz.atoms[m] not in RULES}  # unique_links removes the others
    for metal in centres:
        bound = {i for pair in links if metal in pair for i in pair}
        lengths = {i: xyz.Dmat[metal, i] for i in bound - {metal} if xyz.atoms[i] != 'H' or not near[i]}
        if surplus(lengths, near) is None:
            print(Color.RED + _crowded(f'{xyz.atoms[metal]}{metal + 1} of {name}', len(lengths)) + Color.END)
    # MCPB.py needs one name for each donor that it finds, and one for each bond that it is asked for.
    number = len({i for _, i in known}) + sum(pair not in known and pair[::-1] not in known for pair in bonds)
    if number > MOST_NAMES:
        print(Color.RED + f'MCPB.py has names for {MOST_NAMES} atoms bound to metals, but would need {number} for {name}. '
              'It also counts Si, As, Se and other heavy elements as metals. It will stop after the QM calculations.'
              + Color.END)
    if not centres:
        return
    _, molecule = _molecules(len(near), [*links, *((i, j) for i, around in enumerate(near) for j in around)])
    for n in sorted({*molecule} - {*molecule[centres]}):
        atoms = ', '.join(f'{xyz.atoms[i]}{i + 1}' for i in np.flatnonzero(molecule == n))
        print(Color.RED + f'{atoms} of {name} have no bond to a metal. Unless the QM optimization binds them, MCPB.py '
              'will stop. Remove molecules that are not part of the complex.' + Color.END)


def leap_bonds(directory, names, residues):
    """The bonds to metals in the input of LEaP by the number of their line, as pairs of atoms."""
    place = {f'mol.{residue}.{name}': i for i, (residue, name) in enumerate(zip(residues, names))}
    lines = map(str.split, (Path(directory) / 'LIG_tleap.in').read_text().splitlines())
    return {n: tuple(place[atom] for atom in fields[1:3]) for n, fields in enumerate(lines) if fields[:1] == ['bond']}


def make_room(directory):
    """Leave out bonds in the input of LEaP where it has no room for all of them.

    It would drop the last ones, for example those to a whole ligand, and still report success. Returns
    False if not every ligand can keep its place, or if the complex would fall apart.
    """
    names, residues, elements, x = read_solute(directory)
    bonds, near = leap_bonds(directory, names, residues), neighbours(elements, x)
    length = {n: np.linalg.norm(x[i] - x[j]) for n, (i, j) in bonds.items()}

    # LEaP takes the bonds within a residue from its MOL2 file. Atoms such as Si are residues of their own.
    inner = [(i, j) for i, around in enumerate(near) for j in around if residues[i] == residues[j]]
    single, held = [], {i for i, _ in inner if elements[i] == 'H'}
    for n in sorted(bonds, key=length.get):
        hydrogen = {i for i in bonds[n] if elements[i] == 'H'}
        if hydrogen & held:
            single.append(n)
        held |= hydrogen
    ring = []
    for metal in sorted({i for pair in bonds.values() for i in pair}):
        mine = {sum(pair) - metal: n for n, pair in bonds.items() if metal in pair and n not in single}
        out = surplus({i: length[n] for i, n in mine.items()}, near)
        if out is None:
            print(Color.RED + _crowded(names[metal], len(mine)) + Color.END)
            return False
        ring += [mine[i] for i in out]
    kept = [pair for n, pair in bonds.items() if n not in {*single, *ring}]
    before, _ = _molecules(len(x), [*inner, *bonds.values()])
    after, molecule = _molecules(len(x), [*inner, *kept])
    if after > before:
        apart = [pair for pair in (bonds[n] for n in single) if molecule[pair[0]] != molecule[pair[1]]]
        ends = {i: pair[0] if pair[1] == i else pair[1] for pair in kept for i in pair if elements[i] == 'H'}
        metals = {tuple(sorted((ends[i], pair[0] if pair[1] == i else pair[1])))
                  for pair in apart for i in pair if elements[i] == 'H'}
        print(Color.RED + 'LEaP makes only one bond per hydrogen atom. Without ' + _named(names, x, apart)
              + ', the complex would fall apart. To bind the metals to each other, '
              + _how_to_bind(directory, names, sorted(metals)) + Color.END)
        return False
    if single:
        print(Color.YELLOW + 'LEaP makes only one bond per hydrogen atom, so the topology has none for '
              + _named(names, x, [bonds[n] for n in single]) + '.' + Color.END)
    if ring:
        print(Color.YELLOW + f'LEaP makes at most {MOST_BONDS} bonds per atom, so the topology has none for '
              + _named(names, x, [bonds[n] for n in ring]) + '. The neighbours of these atoms are bound and hold them.'
              + Color.END)
    if single or ring:
        leap = Path(directory) / 'LIG_tleap.in'
        lines = leap.read_text().splitlines(keepends=True)
        leap.write_text(''.join(line for n, line in enumerate(lines) if n not in {*single, *ring}))
    return True


class amberInterface:
    def __init__(self, path: str):
        """
        Interfaces to the Ambertools/Amber program package to set up the simulation and parametrize the complex.

        Parameters:
            :param string path: full path to the folder where parametrization will take place

        Class variables:
            - self.amberhome - path to amber install location
            - self.path - path to the folder where the parametrization will take place
            - self.status - error status, 1 for ok, 0 for error
            - self.original_wd - directory from where this function was called from
            - self.defaultbox - default box size for tleap
        """

        self.defaultbox = 10
        self.amberhome = None
        self.path = path
        self.status = 0
        self.original_wd = os.getcwd()
        os.chdir(self.path)

    def checkpath(self):
        """
        Check if Amber is available in PATH

        Parameters:

        Class variables:
        """
        self.status = 0
        self.amberhome = os.getenv('AMBERHOME')
        if self.amberhome == '':
            print(Color.RED + 'Amber is not in your PATH!!!' + Color.END)
            self.status = 0
        else:
            self.status = 1

    def inputFileGenerator(self, metals, ligands: list):
        """
        Creates an input file for MCPB.py.

        Parameters:
            :param metals: basename of the metal containing files - string or list of strings
            :param list[string] ligands: basename of the ligand containing files - list of strings

        Class variables:
            - self.inputfile = MCPB.py input file
        """
        # Handle both single metal (string) and multiple metals (list)
        if isinstance(metals, str):
            metals = [metals]

        metals, ligands = list(metals), list(ligands)
        if not metals or len(set(metals + ligands)) != len(metals) + len(ligands):
            raise ValueError('MCPB requires metal ions and distinct metal and ligand residue names')

        # Generate ion_ids (1-indexed, one for each metal)
        ion_ids = ' '.join(str(i + 1) for i in range(len(metals)))

        # Generate ion_mol2files line
        ion_mol2files = ' '.join(f'{m}.mol2' for m in metals)

        # Generate naa_mol2files and frcmod_files lines
        naa_mol2files = '.mol2 '.join(ligands) + '.mol2' if ligands else ''
        frcmod_files = '.frcmod '.join(ligands) + '.frcmod' if ligands else ''

        self.inputfile = f'''original_pdb Full_PDB.pdb
group_name LIG
cut_off 2.8
ion_ids {ion_ids}
software_version g16
ion_mol2files {ion_mol2files}
'''
        if ligands:
            self.inputfile += f'naa_mol2files {naa_mol2files}\nfrcmod_files {frcmod_files}\n'

        f = open(self.path + '/input.in', 'w')
        f.write(self.inputfile)
        f.close()

    def antechamber(self, name: str, charge: int) -> int:
        """
        Run Amber antechamber

        Parameters:
            :param string name: basename of the structure
            :param int charge: charge of the structure

        Class variables:
        """
        print('Running antechamber for {}.pdb'.format(name))
        # RESP charges replace these ones, and only their sum is used before. One AM1 energy is therefore
        # enough. The optimization and the search for BCC corrections take hours for a large macrocycle.
        antechamberCommand = (
            'antechamber -fi pdb -fo mol2 -i {}.pdb -o {}.mol2 -c mul -ek "qm_theory=\'AM1\', maxcyc=0, '
            'ndiis_attempts=700" -pf y -nc {} > antechamber_{}.out').format(name, name, int(float(charge)), name)
        calc = subprocess.run([antechamberCommand], shell=True)
        if calc.returncode == 0:
            print('Antechamber completed successfully for {}.pdb\n'.format(name))
            self.status = 1
        else:
            self.status = 0

        return self.status

    def _environment(self):
        """The environment for MCPB.py, in which it knows the element of every metal.

        It looks this up by the names of residue and atom, and else takes the first letter of the atom. The
        second iridium atom of a complex, in residue M2, would be iodine. None if it knows all of them.
        """
        folder, names = Path(self.path), []
        for line in (folder / 'input.in').read_text().splitlines():
            if line.startswith('ion_mol2files '):
                residues = [Path(name).stem for name in line.split()[1:]]
                names = [(residue, (folder / f'{residue}.pdb').read_text()[12:16].strip()) for residue in residues]
        names = [(residue, atom) for residue, atom in names if residue != atom or atom == 'AS']
        if not names:
            return None
        site = folder / 'pymsmt_names'
        site.mkdir(exist_ok=True)
        # Python runs a file with this name before any script.
        (site / 'sitecustomize.py').write_text(f'''"""Written by PyConSolv. Metals that MCPB.py does not know by these names."""
from pymsmt.mol.element import METAL_PDB

known = {{atom: entry for (_, atom), entry in METAL_PDB.items()}}
METAL_PDB.update({{(residue, atom): known[atom] for residue, atom in {names}}})
''')
        return dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(site), os.getenv('PYTHONPATH')])))

    def runMCPB(self, step: str):
        """
        Run MCPB.py

        Parameters:
            - step = string, representing the step of MCPB.py to run

        Class variables:
        """
        os.chdir(self.path)
        MCPBCommand = 'MCPB.py -i input.in -s {} > MCPB_s{}.out'.format(step, step)
        calc = subprocess.run([MCPBCommand], shell=True, env=self._environment())
        if calc.returncode == 0:
            print('MCPB.py step {} completed successfully\n'.format(step))
            if step == '1':
                unique_links(self.path)
            self.status = 1
        else:
            self.status = 0
        return self.status

    def changeBoxSize(self, tleapfile: str,  sizeadd: int = 5):
        """
        Change system box size by adding to it

        Parameters:
            :param str tleapfile: location of tleapfile
            :param int sizeadd: by what value should be the size changed

        Class variables:
        """
        tleap = TleapAdder(os.getcwd(), None, None)
        tleap.changeTleapBox(sizeadd, tleapfile)

    def equilibrate(self, cpus: int=8):
        """
        Run equilibration with amber

        Parameters:
            :param int cpus: number of cpus to be used with pmemd.MPI

        Class variables:
        """

        os.chdir(self.path + '/../equilibration')
        arguments = ' -O -i {:02d}.in -o {:02d}.out -p LIG_solv.prmtop -c {:02d}.rst7 -r {:02d}.rst7 -ref {:02d}.rst7'
        programs = md_programs(cpus)
        if programs[0] == programs[1]:
            print('pmemd.cuda is not on PATH. The equilibration runs on the CPU, which takes much longer.\n')
        equilibrateCommand = [program + arguments for program in programs]
        gpucodeerror = ' Periodic box dimensions have changed too much from their initial values'
        boxsizeerror = ' Small box detected'
        topologyerror = 'Error: Bad topology file'
        i = 1
        while i < 22:
            # if i != 3:
            calc = subprocess.run(equilibrateCommand[0].format(i, i, i - 1, i, i - 1), shell=True, stdout=subprocess.PIPE)

            if calc.stdout is not None:
                if gpucodeerror in calc.stdout.decode():
                    print('{}. Switching to CPU code for this step.\n'.format(gpucodeerror))
                    calc = subprocess.run(equilibrateCommand[1].format(i, i, i - 1, i, i - 1), shell=True)
            if calc.stdout is not None:
                if boxsizeerror in calc.stdout.decode():
                    print('{}. Increasing box size to fix this issue.\n'.format(boxsizeerror))
                    self.changeBoxSize(self.path + '/LIG_tleap.in')
                    os.chdir(self.path)
                    self.runTleap()
                    try:
                        shutil.copyfile(self.path + '/LIG_solv.prmtop', self.path + '/../equilibration/LIG_solv.prmtop')
                        shutil.copyfile(self.path + '/LIG_solv.inpcrd', self.path + '/../equilibration/00.rst7')
                    except:
                        print('Could not copy files\n')
                    os.chdir(self.path + '/../equilibration')
                    i = 1
                    continue
            # if calc.stdout is not None:
            #     if gpucodeerror in calc.stdout.decode():
            #         parmed = Parmed(self.path + '/../equilibration')
            #         parmed.checkTop('LIG_solv')
            #         parmed.checkTop('LIG_dry')


            if calc.returncode == 0:
                print('Equlibration step {} completed successfully\n'.format(i))
                self.status = 1
            else:
                self.status = 0
                print('Equlibration step {} failed!\n'.format(i))
                f = open(self.path + '/../equilibration/restart_equil.sh','w')
                for j in range(i, 22):
                    if j != 3:
                        f.write(equilibrateCommand[0].format(j, j, j - 1, j, j - 1) + '\n')
                    else:
                        f.write(equilibrateCommand[1].format(j, j, j - 1, j, j - 1) + '\n')
                f.close()
                return self.status
            i += 1
        return self.status

    def runTleap(self):
        """
        Run tleap

        Parameters:

        Class variables:
        """

        tleapCommand = 'tleap -f LIG_tleap.in > tleap.log'
        calc = subprocess.run([tleapCommand], shell=True)
        full = re.findall(r'maximum coordination exceeded on \.R<(\S+) \d+>\.A<(\S+)', Path('tleap.log').read_text())
        if full:
            print(Color.RED + 'LEaP has left out bonds, because these atoms had no room for them: '
                  + ', '.join(f'{atom} of {residue}' for residue, atom in dict.fromkeys(full)) + Color.END)
            self.status = 0
        elif calc.returncode == 0:
            parmed = Parmed(self.path)
            parmed.checkTop('LIG_solv')
            parmed.checkTop('LIG_dry')
            print('Tleap completed successfully\n')
            self.status = 1
        else:
            print('Warning, something went wrong while running Tleap!')
            self.status = 0
        return self.status

    def runParmchk2(self, name: str):
        """
        Run parmchk2

        Parameters:
            :param string name: basename of the structure

        Class variables:
        """
        parmchk2Command = 'parmchk2 -i {}.mol2 -o {}.frcmod -f mol2'.format(name[1], name[1])
        calc = subprocess.run([parmchk2Command], shell=True)
        if calc.returncode == 0:
            print('Generated {}.frcmod...\n'.format(name[1]))
            warn_unknown(name[1] + '.frcmod')
            self.status = 1
        else:
            self.status = 0
        return self.status

    def equil(self, path: str, restrained_residue: str='1', restrain: str = None, cart: str = None, cartstr: int = 100):
        """
        Create input files for a stepwise equilibration

        Parameters:
            :param string path: full path to the location of the solvated structure
            :param string restrained_residue: residue to be restrained in steps 1-19
            :param str restrain: definition of restraint
            :param str cart: labels of cartesian restraints
            :param int cartstr: strength of cartesian restrains

        Class variables:
        """

        minseq = np.array([1000, 500, 200, 100, 50, 20, 10, 5, 4, 3, 2, 1, 0.5])
        # print('Restrain Y is:\n {}'.format(restrain))
        if cart is not None:
            minseq[np.argwhere(minseq < cartstr)] = cartstr
            restrained_residue = cart

        if restrain is not None:
            nmropt = ', nmropt = 1'
        else:
            nmropt = ''
            restrain = ''
        # default amber settings
        minheader = "minimization\n&cntrl\n\timin=1,ncyc=500,maxcyc=1000,ntr=1,cut=8.0{},\n\t".format(nmropt)
        nvtheader = "equilibration\n&cntrl\n\tntb=1,ntc=2,ntf=2,ntt=3,gamma_ln=2.0,cut=8.0,\n\t"
        nptheader = "pressure equilibration\n&cntrl\n\tntb=2,ntp=1,pres0=1.0,tautp=2.0,\n\tntc=2,ntf=2,ntt=3,gamma_ln=2.0,\n\ttempi=300.0,temp0=300.0{},\n\t".format(nmropt)
        nvtheader2 = "equilibration\n&cntrl\n\tntb=1,ntc=2,ntf=2,ntt=3,ntr=1,gamma_ln=2.0,cut=8.0\n\t"

        restrained_residue = restrained_residue
        data = [[minheader, 'restraint_wt=1000.0,restraintmask="!@H="\n/\n{}'.format(restrain)],  # 1
                [minheader, 'restraint_wt=1000.0,restraintmask="!@H=&:{}",\n/\n{}'.format(restrained_residue, restrain)],  # 2
                [nvtheader,
                 'ntr=1,restraint_wt=1000.0,restraintmask="!@H=&:{}",\n\tnstlim=100000,nmropt=1,dt=0.001,\n/\n'.format(
                     restrained_residue) + '&wt TYPE=\'TEMP0\', istep1=0, istep2=100000, value1=100.0,value2=300.0 /\n&wt TYPE=\'END\' /\n{}'.format(restrain.replace('&wt TYPE=\'END\' /',''))],
                # 3
                [nptheader, 'ntr=1,restraint_wt=1000.0,restraintmask="!@H=&:{}",\n\tnstlim=30000,dt=0.001,\n/\n{}'.format(
                    restrained_residue, restrain)],  # 4s
                [nptheader, 'ntr=1,restraint_wt=1000.0,restraintmask="!@H=&:{}",\n\tnstlim=70000,dt=0.001,\n/\n{}'.format(
                    restrained_residue, restrain)],  # 4
                [nvtheader,
                 'ntr=1,restraint_wt=1000.0,restraintmask="!@H=&:{}",\n\tnstlim=100000,dt=0.001,nmropt=1,\n/\n'.format(
                     restrained_residue) + '&wt TYPE=\'TEMP0\', istep1=0, istep2=100000, value1=300.0,value2=100.0 /\n&wt TYPE=\'END\' /\n{}'.format(restrain.replace('&wt TYPE=\'END\' /',''))],
                # 5
                [minheader,
                 'restraint_wt={:0.1f},restraintmask="!@H=&:{}",\n/\n{}'.format(minseq[0], restrained_residue, restrain)],  # 6
                [minheader,
                 'restraint_wt={:0.1f},restraintmask="!@H=&:{}",\n/\n{}'.format(minseq[1], restrained_residue, restrain)],  # 7
                [minheader,
                 'restraint_wt={:0.1f},restraintmask="!@H=&:{}",\n/\n{}'.format(minseq[2], restrained_residue, restrain)],  # 8
                [minheader,
                 'restraint_wt={:0.1f},restraintmask="!@H=&:{}",\n/\n{}'.format(minseq[3], restrained_residue, restrain)],  # 9
                [minheader,
                 'restraint_wt={:0.1f},restraintmask="!@H=&:{}",\n/\n{}'.format(minseq[4], restrained_residue, restrain)],  # 10
                [minheader,
                 'restraint_wt={:0.1f},restraintmask="!@H=&:{}",\n/\n{}'.format(minseq[5], restrained_residue, restrain)],  # 11
                [minheader,
                 'restraint_wt={:0.1f},restraintmask="!@H=&:{}",\n/\n{}'.format(minseq[6], restrained_residue, restrain)],  # 12
                [minheader,
                 'restraint_wt={:0.1f},restraintmask="!@H=&:{}",\n/\n{}'.format(minseq[7], restrained_residue, restrain)],  # 13
                [minheader,
                 'restraint_wt={:0.1f},restraintmask="!@H=&:{}",\n/\n{}'.format(minseq[8], restrained_residue, restrain)],  # 14
                [minheader,
                 'restraint_wt={:0.1f},restraintmask="!@H=&:{}",\n/\n{}'.format(minseq[9], restrained_residue, restrain)],  # 15
                [minheader,
                 'restraint_wt={:0.1f},restraintmask="!@H=&:{}",\n/\n{}'.format(minseq[10], restrained_residue, restrain)],  # 16
                [minheader,
                 'restraint_wt={:0.1f},restraintmask="!@H=&:{}",\n/\n{}'.format(minseq[11], restrained_residue, restrain)],  # 17
                [minheader,
                 'restraint_wt={:0.1f},restraintmask="!@H=&:{}",\n/\n{}'.format(minseq[12], restrained_residue, restrain)],  # 18
                [nvtheader.replace(',ntr=1', ''),
                 'nstlim=200000,dt=0.001,nmropt=1,\n/\n' + '&wt TYPE=\'TEMP0\', istep1=0, istep2=200000, value1=100.0,value2=300.0 /\n&wt TYPE=\'END\' /\n{}'.format(restrain.replace('&wt TYPE=\'END\' /',''))],
                # 19
                [nptheader, 'nstlim=50000,dt=0.001,\n/\n{}'.format(restrain)]]  # 20

        # write input files
        if cart is not None:
            data[19][1] = data[19][1].replace('nmropt=1',
                                'nmropt=1,ntr=1,\nrestraint_wt={},restraintmask="!@H=&:{}"'.format(cartstr,cart))
            data[20][1] = data[20][1].replace('dt=0.001,',
                                'dt=0.001,ntr=1,\nrestraint_wt={},restraintmask="!@H=&:{}",'.format(cartstr, cart))
        for i in range(21):

            f = open(path + '/equilibration/{:>02}.in'.format(i + 1), 'w')
            f.write(data[i][0])
            f.write(data[i][1])
            f.close()

    def readMetalBonds(self, path: str) -> list:
        """
        Read atom-metal bond file

        Parameters:
            :param string path: full path to the folder containing the metalConnections file

        Returns:
            - metalbonds = [a] list of strings formatted as 'metalID @atomElementatomID atomID'
        Class variables:
        """

        metalbonds = []
        f = open(path + '/metalConnections', 'r')
        for line in f:
            metalbonds.append('{}-{} {}'.format(line.split()[0], line.split()[2], line.split()[1]))
        f.close()
        return metalbonds

    def readConnections(self, path: str) -> list:
        """
        Read atom-atom bond file

        Parameters:
            :param string path = full path to the folder containing the Connections file

        Returns:
            - connections = [a] list of atom ids, in the new pdb order
        Class variables:
        """

        connections = []
        f = open(path + '/Connections', 'r')
        for line in f:
            connections = connections + line.split()
        f.close()
        return connections

    @staticmethod
    def checkQMOrder(path: str):
        """A QM Hessian cannot be used with a differently ordered MCPB model."""
        order = [int(i) for i in (Path(path) / 'Connections_old').read_text().split()]
        if order != list(range(len(order))):
            raise ValueError('Atom order changed during optimization. Restart from the optimized '
                             'XYZ with --noopt before using the Hessian with MCPB.')

    def checkMCPBBonds(self, path: str):
        """Request missing metal bonds by PDB serial, including bridging ligands.

        The step-1 summary only reports whether *any* metal has a given
        ligand. The standard fingerprint records the actual LINK pairs.
        """
        path = Path(path)
        detected = _linked(path)
        missing = []
        with (path / 'metalConnections').open() as source:
            for line in source:
                first, _, second = line.split()
                pair = tuple(sorted((int(first) + 1, int(second) + 1)))
                if pair not in detected:
                    missing.append(f'{pair[0]}-{pair[1]}')
                    detected.add(pair)
        if not missing:
            return True

        inputfile = path / 'input.in'
        requested = {pair for line in inputfile.read_text().splitlines()
                     if line.startswith('add_bonded_pairs ') for pair in line.split()[1:]}
        if requested.intersection(missing):
            raise ValueError('MCPB did not generate the requested metal bonds: ' + ', '.join(missing))
        with inputfile.open('a') as output:
            for pair in missing:
                output.write(f'add_bonded_pairs {pair}\n')
        return False

    def tleapChecker(self, path: str):
        """
        Remove duplicate lines that can sometimes appear within tleap

        Parameters:
            :param string path: full path to the folder containing the LIG_tleap.in file

        Class variables:
        """

        tmp = []
        f = open(path + '/LIG_tleap.in', 'r')
        for line in f:
            if line in tmp:
                continue
            else:
                tmp.append(line)
        f.close()

        f = open(path + '/LIG_tleap.in', 'w')
        for line in tmp:
            f.write(line)
        f.close()

    def tleapNoMetal(self, path: str, name: str = 'LIG'):
        """
        Remove duplicate lines that can sometimes appear within tleap

        Parameters:
            :param string path: full path to the folder containing the LIG_tleap.in file
            :param string name: name of the ligand file

        Class variables:
        """

        file = '''source oldff/leaprc.ff19SB
source leaprc.gaff
LIG = loadmol2 LIG.mol2
loadamberparams LIG.frcmod
check LIG
saveoff LIG LIG.lib
saveamberparm LIG LIG.prmtop LIP.rst7
quit
        '''.replace('LIG', name)
        f = open(path + '/LIG_tleap.in', 'w')
        f.write(file)
        f.close()

    def tleapNoMetalSolv(self, path: str, name: str = 'LIG'):
        """
        Remove duplicate lines that can sometimes appear within tleap

        Parameters:
            :param string path: full path to the folder containing the LIG_tleap.in file
            :param string name: name of the ligand file

        Class variables:
        """

        file = '''source oldff/leaprc.ff99SB
source leaprc.gaff
source leaprc.water.tip3p
LIG = loadmol2 LIG.mol2 
loadamberparams LIG.frcmod
saveamberparm LIG LIG_dry.prmtop LIG_dry.inpcrd
savepdb LIG LIG_dry.pdb
solvatebox LIG TIP3PBOX {} iso
savepdb LIG LIG_solv.pdb
saveamberparm LIG LIG_solv.prmtop LIG_solv.inpcrd
quit
'''.replace('LIG', name).format(self.defaultbox)
        f = open(path + '/LIG_tleap.in', 'w')
        f.write(file)
        f.close()

    def prepare(self, path, restrain: str = None, cart: str = None, cartstr: int = 100):
        self.checkpath()
        self.equil(path, restrain=restrain, cart= cart, cartstr= cartstr)