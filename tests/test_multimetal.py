"""Cross-check XYZ, PDB, MCPB and RESP atom identities without external executables."""
import shutil
import unittest
from pathlib import Path
from subprocess import run
from unittest.mock import Mock, patch

import numpy as np

from PyConSolv.ConfGen import PyConSolv
from PyConSolv.interfaces.amber import amberInterface, make_room, unique_links, warn_early, warn_unbound
from PyConSolv.misc.inputparser import XYZ, missing_bonds, surplus
from tests.helpers import TempDir, radii_files, write_pdb


# The oxygen precedes the Fe centres in the XYZ and bridges both. The
# chlorido ligand belongs to Cu. Repeated Fe atoms have different charges.
COMPLEX = """5
Fe-O-Fe and Cu-Cl
O      0.00000  0 0
FE    -1.90012  0 0
Cl     8.00000  0 0
Fe     1.90000  0 0
Cu     6.00000  0 0
"""


class TestMultipleMetals(unittest.TestCase):
    def setUp(self):
        tmp = TempDir()
        self.root = Path(tmp.__enter__())
        self.addCleanup(tmp.__exit__, None, None, None)
        self.work = self.root / 'MCPB_setup'
        self.work.mkdir()
        self.input = self.work / 'input.xyz'
        self.input.write_text(COMPLEX)
        self.xyz = XYZ(*radii_files())
        self.amber = amberInterface(str(self.work))

    def prepare(self):
        self.xyz.prepareMCPB(str(self.input))
        self.xyz.writeConnections(str(self.work))
        self.xyz.writeMetalConnections(str(self.work))
        (self.work / 'chargeMap.dat').write_text('M2 3\nCU 1\nFE 2\nD -2\nE -1\n')
        self.xyz.writeMol2Files()
        self.amber.inputFileGenerator([m[1] for m in self.xyz.metals],
                                      np.array(self.xyz.ligands)[:, 1])

    def mol2_atom(self, name):
        text = (self.work / f'{name}.mol2').read_text()
        return text.split('@<TRIPOS>ATOM\n')[1].splitlines()[0].split()

    def test_stable_qm_and_pdb_order(self):
        self.xyz.prepareInput(str(self.input))
        qm_lines = self.input.read_text().splitlines()[2:]
        self.assertEqual([line.split()[0] for line in qm_lines], ['Fe', 'Fe', 'Cu', 'O', 'Cl'])
        self.assertAlmostEqual(float(qm_lines[0].split()[1]), -1.90012)
        self.prepare()
        self.amber.checkQMOrder(self.work)
        self.assertEqual(self.xyz.filenames, ['FE.pdb', 'M2.pdb', 'CU.pdb', 'D.pdb', 'E.pdb'])
        pdb = (self.work / 'Full_PDB.pdb').read_text().splitlines()[:-1]
        self.assertEqual([line[17:20].strip() for line in pdb], ['FE', 'M2', 'CU', 'D', 'E'])
        self.assertEqual([int(line[6:11]) for line in pdb], [1, 2, 3, 4, 5])
        self.assertEqual([line[76:78].strip() for line in pdb], ['FE', 'FE', 'CU', 'O', 'Cl'])
        self.assertEqual(self.mol2_atom('FE')[1:], ['FE', '-1.9000', '0.0000', '0.0000', 'FE', '1', 'FE', '2.0000'])
        self.assertEqual(self.mol2_atom('M2')[1:], ['FE', '1.9000', '0.0000', '0.0000', 'FE', '1', 'M2', '3.0000'])
        self.assertIn('ion_ids 1 2 3\n', self.amber.inputfile)
        self.assertIn('ion_mol2files FE.mol2 M2.mol2 CU.mol2\n', self.amber.inputfile)
        self.assertIn('naa_mol2files D.mol2 E.mol2\n', self.amber.inputfile)

    def test_bridge_checked_for_each_metal(self):
        self.prepare()
        self.assertEqual(self.xyz.metalBonds, ['1 @O0 0', '3 @O0 0', '4 @Cl2 2'])
        self.assertEqual((self.work / 'metalConnections').read_text(),
                         '0 @O0 3\n1 @O0 3\n2 @CL0 4\n')
        fp = self.work / 'LIG_standard.fingerprint'
        fp.write_text('LINK 1-FE 4-O0\nLINK 5-CL0 3-CU\n')
        self.assertFalse(self.amber.checkMCPBBonds(self.work))
        self.assertEqual((self.work / 'input.in').read_text(),
                         self.amber.inputfile + 'add_bonded_pairs 2-4\n')
        with self.assertRaisesRegex(ValueError, '2-4'):
            self.amber.checkMCPBBonds(self.work)
        fp.write_text(fp.read_text() + 'LINK 2-FE 4-O0\n')
        self.assertTrue(self.amber.checkMCPBBonds(self.work))

    def test_restart_with_opt_only_resp_and_permuted_xyz(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'order changed'):
            self.amber.checkQMOrder(self.work)
        opt = self.root / 'orca_calculations' / 'opt'
        opt.mkdir(parents=True)
        (opt / 'orca_opt.molden.chg').write_text(
            'O 0 0 0 -0.5\nFe -1.9 0 0 0.3\nCl 8 0 0 -0.4\nFe 1.9 0 0 0.4\nCu 6 0 0 0.2\n')
        (self.work / 'LIG_standard.fingerprint').write_text(
            '1-FE-FE 1 FE -> M1\n2-M2-FE 2 FE -> M2\n3-CU-CU 3 CU -> M3\n'
            '4-D-O0 4 O -> Y1\n5-E-CL0 5 Cl -> Y2\nLINK 1-FE 4-O0\nLINK 2-FE 4-O0\n')
        restart = XYZ(*radii_files())
        restart.path = str(self.work)
        restart.hasMetal = True
        restart.createFinalMol2(str(self.root))
        for name, atomtype, charge in [('FE1', 'M1', 0.3), ('M21', 'M2', 0.4), ('CU1', 'M3', 0.2),
                                       ('D1', 'Y1', -0.5), ('E1', 'Y2', -0.4)]:
            atom = self.mol2_atom(name)
            self.assertEqual(atom[5], atomtype)
            self.assertEqual(atom[7], name)
            self.assertAlmostEqual(float(atom[8]), charge)

    def test_single_letter_metal_does_not_overwrite_ligand(self):
        # K collides with the 11th component's default residue name.
        self.input.write_text('11\nK plus separated atoms\nK 0 0 0\n' +
                              ''.join(f'Cl {i * 4} 0 0\n' for i in range(1, 11)))
        self.xyz.prepareMCPB(str(self.input))
        self.assertEqual(len(set(self.xyz.filenames)), 11)
        self.assertEqual((self.work / 'K.pdb').read_text().split()[2], 'K')
        self.assertTrue(all(len(line) == 78 for line in
                            (self.work / 'Full_PDB.pdb').read_text().splitlines()[:-1]))

    def test_pdb_labels_stay_unique_at_column_limit(self):
        for symbol, count in [('CL', 101), ('H', 1001)]:
            labels = {self.xyz._atomName(symbol, i) for i in range(count)}
            self.assertEqual(len(labels), count)
            self.assertLessEqual(max(map(len, labels)), 4)

    def test_mcpb_knows_the_element_of_every_metal(self):
        """It would take a second iridium atom, in residue M2, for iodine, and stop at arsenic."""
        self.input.write_text('3\n\nIr 0 0 0\nIr 3.5 0 0\nAs 9 0 0\n')
        self.xyz.prepareMCPB(str(self.input))
        residues = [Path(name).stem for name in self.xyz.filenames]
        self.assertEqual(residues, ['IR', 'M2', 'AS'])
        (self.work / 'input.in').write_text('ion_mol2files ' + ' '.join(f'{name}.mol2' for name in residues) + '\n')
        python = shutil.which('MCPB.py') and Path(shutil.which('MCPB.py')).read_text().splitlines()[0][2:].strip()
        if not python or run([python, '-c', 'import pymsmt'], capture_output=True).returncode:
            self.skipTest('needs MCPB.py')
        script = ("from pymsmt.mol.element import METAL_PDB as known, Atnum\n"
                  "print([Atnum[known[pair][0]] for pair in [('IR', 'IR'), ('M2', 'IR'), ('AS', 'AS')]])")
        result = run([python, '-c', script], env=self.amber._environment(), capture_output=True, text=True)
        self.assertEqual(result.stdout, '[77, 77, 33]\n', result.stderr)

    def test_each_bond_to_a_metal_is_listed_once(self):
        """MCPB.py divides by zero if one of two atoms that it counts as metals is bound to itself."""
        fingerprint = self.work / 'LIG_standard.fingerprint'
        atoms = '1-RE-RE 1 RE -> M1\n2-M2-RE 2 RE -> Y1\n3-C-O1 3 O -> Y2\n'
        fingerprint.write_text(atoms + 'LINK 1-RE 3-O1\nLINK 1-RE 2-RE\nLINK 2-RE 2-RE\nLINK 1-RE 3-O1\n'
                                       'LINK 2-RE 1-RE\n')
        unique_links(self.work)
        self.assertEqual(fingerprint.read_text(), atoms + 'LINK 1-RE 3-O1\nLINK 1-RE 2-RE\n')

    def test_selenium_is_not_bound_to_second_neighbours(self):
        """MCPB.py counts it as a metal and binds all N, O, S and halogen atoms within 2.8 A to it."""
        write_pdb(self.work, [(1, 'Fe', 0, 0, 0), (2, 'Se', 2.35, 0, 0), (3, 'C', 2.85, 1.864, 0),
                              (3, 'O', 4.009, 2.174, 0), (4, 'N', 0, -2.0, 0)])
        fingerprint, wanted = self.work / 'LIG_standard.fingerprint', self.work / 'metalConnections'
        atoms = ('1-FE-FE1 1 FE -> M1\n2-SE-SE2 2 SE -> Y1\n3-C-C3 3 c -> Y2\n3-C-O4 4 {:<2} -> {:<2}\n'
                 '4-D-N5 5 N -> Y4\n')
        real = 'LINK 1-FE1 2-SE2\nLINK 1-FE1 5-N5\nLINK 2-SE2 3-C3\n'
        found = atoms.format('o', 'Y3') + real + 'LINK 2-SE2 4-O4\nLINK 2-SE2 1-FE1\nLINK 2-SE2 2-SE2\n'
        wanted.write_text('0 @SE2 1\n1 @C3 2\n0 @N5 4\n')
        fingerprint.write_text(found)
        unique_links(self.work)
        self.assertEqual(fingerprint.read_text().split(), (atoms.format('o', 'o') + real).split())
        # A bond that the user lists stays.
        wanted.write_text(wanted.read_text() + '1 @O4 3\n')
        fingerprint.write_text(found)
        unique_links(self.work)
        self.assertEqual(fingerprint.read_text(), atoms.format('o', 'Y3') + real + 'LINK 2-SE2 4-O4\n')

    def test_mcpb_failure_is_reported(self):
        (self.work / 'input.in').write_text('ion_ids 1\n')
        with patch('subprocess.run') as run:
            run.return_value.returncode = 1
            self.assertEqual(self.amber.runMCPB('1'), 0)


# The table of radii ends at 2.46 A for W-P. MCPB.py adds no bonds to P either.
PHOSPHINE = """15
[W(CO)5(PH3)]
W 0 0 0
P 0 0 -2.52
H 1.17 0 -3.31
H -0.585 1.013 -3.31
H -0.585 -1.013 -3.31
C 0 0 2.02
O 0 0 3.17
C 2.04 0 0
O 3.19 0 0
C -2.04 0 0
O -3.19 0 0
C 0 2.04 0
O 0 3.19 0
C 0 -2.04 0
O 0 -3.19 0
"""


def written(rows):
    return f'{len(rows)}\n\n' + ''.join('%s %.6f %.6f %.6f\n' % tuple(row) for row in rows)


def perceived(*rows):
    """The bonds that the pipeline sees between these atoms, each given as element, x, y and z."""
    with TempDir() as tmp:
        path = Path(tmp, 'input.xyz')
        path.write_text(written(rows))
        xyz = XYZ(*radii_files())
        xyz.prepareInput(str(path))
        return xyz


def ring(height, tilt=0.0, atoms=5):
    """Carbon and hydrogen atoms of a cyclopentadienyl ligand below or above a metal in the origin."""
    angle, tilt = 2 * np.pi * np.arange(atoms) / atoms, np.radians(tilt)
    unit = np.c_[np.cos(angle), np.sin(angle), 0 * angle]
    turn = np.array([[np.cos(tilt), 0, np.sin(tilt)], [0, 1, 0], [-np.sin(tilt), 0, np.cos(tilt)]])
    return [(element, *x) for element, radius in (('C', 1.21), ('H', 2.29))
            for x in radius * unit @ turn.T + [0, 0, height]]


def printed(function, *arguments):
    """What a function prints, and what it returns."""
    with patch('builtins.print') as show:
        result = function(*arguments)
    return ' '.join(str(call.args[0]) for call in show.call_args_list), result


class TestLongBonds(unittest.TestCase):
    def test_ligand_without_any_bond_gets_the_likely_one(self):
        with TempDir() as tmp:
            work = Path(tmp) / 'MCPB_setup'
            work.mkdir()
            (work / 'input.xyz').write_text(PHOSPHINE)
            xyz, amber = XYZ(*radii_files()), amberInterface(str(work))
            xyz.prepareMCPB(str(work / 'input.xyz'))
            self.assertEqual({pair: round(length, 2) for pair, length in xyz.addedBonds.items()}, {(0, 1): 2.52})
            xyz.writeConnections(str(work))
            xyz.writeMetalConnections(str(work))
            pairs = [line.split() for line in (work / 'metalConnections').read_text().splitlines()]
            self.assertEqual(sorted(name[:2] for _, name, _ in pairs), ['@C'] * 5 + ['@P'])
            # MCPB.py does not find these bonds itself and is asked for them.
            (work / 'LIG_standard.fingerprint').write_text('')
            (work / 'input.in').write_text('')
            self.assertFalse(amber.checkMCPBBonds(work))
            self.assertEqual((work / 'input.in').read_text().split(),
                             [word for i in (6, 8, 10, 12, 14, 2) for word in ('add_bonded_pairs', f'1-{i}')])

            conf = PyConSolv.__new__(PyConSolv)
            conf.xyz = xyz
            with patch('builtins.print') as show:
                conf._nameAddedBonds()
            (message,), _ = show.call_args
            self.assertIn('W1 and P2 of input.xyz are 2.52 A apart and treated as bonded', message)

    def test_metals_that_no_ligand_holds_together_are_bound(self):
        """Only the bond between them keeps the halves of Mn2(CO)10 together, but not those of Rh2(OAc)4."""
        half = [('Mn', 0, 0, 1.46), ('C', 0, 0, 3.26), ('O', 0, 0, 4.41),
                *((element, x * r, y * r, 1.5) for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1))
                  for element, r in (('C', 1.85), ('O', 3.0)))]
        turn = np.sqrt(0.5)
        other = [(element, turn * (x - y), turn * (x + y), -z) for element, x, y, z in half]
        xyz = perceived(*half, *other)
        self.assertEqual({pair: round(length, 2) for pair, length in xyz.addedBonds.items()}, {(0, 11): 2.92})
        self.assertEqual(len(xyz.metalBonds), 11)

        bridges = [(element, x * r, y * r, z) for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1)) for element, r, z in (
            ('O', 2.03, 1.12), ('O', 2.03, -1.12), ('C', 2.65, 0), ('H', 3.75, 0))]
        with TempDir() as tmp:
            work = Path(tmp, 'MCPB_setup')
            work.mkdir()
            (work / 'input.xyz').write_text(written([('Rh', 0, 0, 1.2), ('Rh', 0, 0, -1.2), *bridges]))
            xyz = XYZ(*radii_files())
            xyz.prepareMCPB(str(work / 'input.xyz'))
            self.assertEqual((len(xyz.metalBonds), xyz.addedBonds), (8, {}))
            xyz.writeConnections(str(work))
            xyz.writeMetalConnections(str(work))
            pairs = [line.split() for line in (work / 'metalConnections').read_text().splitlines()]
            (work / 'LIG_standard.fingerprint').write_text(''.join(
                f'LINK {int(metal) + 1}-RH {int(atom) + 1}-O\n' for metal, _, atom in pairs))
            text, _ = printed(warn_unbound, work)
        self.assertIn('There is no bond for RH-RH (2.40 A), because ligands hold these metals together', text)
        self.assertTrue(text.split('\x1b')[1].endswith('\n0 @RH 1'), text)

    def test_hydrides_do_not_hold_metals_together(self):
        """LEaP makes one bond per hydrogen atom, so [H2Re2(CO)8] would fall into two halves."""
        carbonyls = [(element, (0.5 * 3.14 + r * 0.6) * side, r * 0.8 * y, 0) for side in (1, -1) for y in (1, -1)
                     for element, r in (('C', 1.95), ('O', 3.1))]
        rows = [('Re', 1.57, 0, 0), ('Re', -1.57, 0, 0), ('H', 0, 0, 1.0), ('H', 0, 0, -1.0), *carbonyls]
        xyz = perceived(*rows)
        self.assertEqual({pair: round(length, 2) for pair, length in xyz.addedBonds.items()
                          if 'H' not in xyz.atoms[list(pair)]}, {(0, 1): 3.14})
        with TempDir() as tmp:
            work, _ = self.leap_input(tmp, rows, centres=2)
            before = (work / 'LIG_tleap.in').read_text()
            message, result = printed(make_room, work)
            self.assertFalse(result)  # there is no bond between the metals in this input
            self.assertIn('the complex would fall apart. To bind the metals to each other, append', message)
            self.assertIn('\n0 @RE 1', message)
            self.assertEqual((work / 'LIG_tleap.in').read_text(), before)
            (work / 'LIG_tleap.in').write_text(before.replace('quit', 'bond mol.1.RE mol.2.RE\nquit'))
            message, result = printed(make_room, work)
            self.assertTrue(result)
            self.assertIn('LEaP makes only one bond per hydrogen atom', message)

    def test_heavy_donors_in_a_chelate_are_bound(self):
        """Tellurium and antimony are metals for MCPB.py, and the nitrogen atom already holds this ligand."""
        chelate = [('N', -0.3, 2.13, 0), ('C', 1.0, 2.8, 0.4), ('C', 2.1, 2.3, -0.5)]
        for element, length, bound in (('Te', 2.57, True), ('Sb', 2.50, True), ('Te', 3.3, False)):
            with self.subTest(element, length=length):
                xyz = perceived(('Pd', 0, 0, 0), (element, length, 0.2, 0), *chelate, ('Cl', 0, -2.3, 0), ('Cl', -2.3, 0, 0))
                self.assertEqual((0, 1) in xyz.addedBonds, bound)
        # An oxygen atom between them does not make a bond.
        self.assertNotIn((0, 1), perceived(('Zr', 0, 0, 0), ('Sn', 3.5, 0, 0), ('O', 1.75, 0.9, 0)).addedBonds)

    def test_counterion_stays_free(self):
        xyz = perceived(('Zn', 0, 0, 0), ('Cl', 2.2, 0, 0), ('Cl', -2.2, 0, 0), ('I', 0, 0, 3.4))
        self.assertEqual(xyz.metalBonds, ['0 @Cl1 1', '0 @Cl2 2'])
        self.assertEqual(xyz.addedBonds, {})
        bonds = missing_bonds(xyz.atoms, xyz.coords, [(0, 1), (0, 2)])
        self.assertEqual({pair: usual for pair, (_, usual) in bonds.items()}, {(0, 3): False})

    def test_other_missing_bonds_are_named_with_their_remedy(self):
        """Some carbon atoms of a slightly tilted cyclopentadienyl ligand are closer than others."""
        table = XYZ(*radii_files())
        height = np.sqrt((table.metalRadius['ZR'] + table.db['C'])**2 - 1.21**2)  # at the limit
        rows = [('Zr', 0, 0, 0), *ring(height, tilt=5)]
        rows += [('Cl', 2 * np.cos(a), 2 * np.sin(a), -1.4) for a in (0, 2.1, 4.2)]
        with TempDir() as tmp:
            work = Path(tmp, 'MCPB_setup')
            work.mkdir()
            (work / 'input.xyz').write_text(written(rows))
            xyz, amber = XYZ(*radii_files()), amberInterface(str(work))
            xyz.prepareMCPB(str(work / 'input.xyz'))
            self.assertEqual(xyz.addedBonds, {})
            complete = perceived(*rows)
            complete.addMissingBonds()  # as in a CHARMM job, where the user cannot add them
            self.assertEqual(len(complete.metalBonds), 8)
            self.assertEqual(len(complete.addedBonds), 8 - len(xyz.metalBonds))
            xyz.writeConnections(str(work))
            xyz.writeMetalConnections(str(work))
            connections, fingerprint = work / 'metalConnections', work / 'LIG_standard.fingerprint'
            pairs = [line.split() for line in connections.read_text().splitlines()]
            found = [name for _, name, _ in pairs if name[1] == 'C' and name[2] != 'l' and name[2] != 'L']
            self.assertIn(len(found), range(1, 5))
            fingerprint.write_text(''.join(f'LINK {int(a) + 1}-ZR {int(b) + 1}-{name[1:]}\n' for a, name, b in pairs))
            (work / 'input.in').write_text('')
            self.assertTrue(amber.checkMCPBBonds(work))

            message, _ = printed(warn_unbound, work)
            self.assertIn('but neighbours of these atoms are bound to the metal. If you want one, append', message)
            self.assertNotIn('nothing will hold', message)
            self.assertIn(f'to {work}/metalConnections', message)
            self.assertIn(f'into {tmp}/pyconsolv.restart', message)
            lines = message.split('command.\n')[1].split('\x1b')[0].splitlines()
            self.assertEqual(len(lines), 5 - len(found))
            labels = [line[12:16].strip() for line in (work / 'Full_PDB.pdb').read_text().splitlines()]
            for line in lines:  # the names are those of the PDB file
                _, name, index = line.split()
                self.assertEqual(name, '@' + labels[int(index)])
            for folder, advice in (('substructure', 'for the capped model and for the full structure'),
                                   ('regions', 'cannot add bonds in a job with --independent')):
                Path(tmp, folder).mkdir()
                self.assertIn(advice, printed(warn_unbound, work)[0])

            # The named lines make the next run of MCPB.py add the bonds.
            connections.write_text(connections.read_text() + '\n'.join(lines) + '\n')
            self.assertFalse(amber.checkMCPBBonds(work))
            added = (work / 'input.in').read_text().split()[1::2]
            self.assertEqual(added, [f'1-{int(line.split()[2]) + 1}' for line in lines])
            fingerprint.write_text(fingerprint.read_text() + ''.join(
                'LINK {}-ZR {}-C\n'.format(*pair.split('-')) for pair in added))
            self.assertEqual(printed(warn_unbound, work)[0], '')

    def test_metals_within_a_ligand_do_not_count(self):
        """Selenium is in the list of metals. Its bond to carbon does not bind the phosphine to tungsten."""
        xyz = perceived(('W', 0, 0, 0), ('P', 0, 0, -2.52), ('H', 1.17, 0, -3.31), ('H', -0.585, 1.013, -3.31),
                        ('C', -0.89, -1.55, -3.12), ('Se', 0.1, -3.2, -3.0), ('H', -1.6, -1.55, -2.3),
                        ('H', -1.4, -1.6, -4.1), ('C', 0, 0, 2.02), ('O', 0, 0, 3.17))
        self.assertEqual({pair: round(length, 2) for pair, length in xyz.addedBonds.items()}, {(0, 1): 2.52})

    def test_atom_between_two_donors_is_not_bound(self):
        """MCPB.py would give the carbon atom of a chelating carboxylate a bond to the metal."""
        for metal, length in (('Re', 2.25), ('Cd', 2.30), ('Cd', 2.65)):  # missed, seen and weak bonds
            with self.subTest(metal, length=length):
                middle = np.sqrt(length**2 - 1.09**2)
                xyz = perceived((metal, 0, 0, 0), ('O', middle, 1.09, 0), ('O', middle, -1.09, 0),
                                ('C', middle + 0.654, 0, 0), ('H', middle + 1.754, 0, 0), ('Cl', -2.3, 0, 0))
                self.assertEqual(sorted(bond.split()[1] for bond in xyz.metalBonds), ['@Cl5', '@O1', '@O2'])
                bonds = missing_bonds(xyz.atoms, xyz.coords, [(0, 1), (0, 2), (0, 5)])
                self.assertEqual(bonds, {})

    def leap_input(self, tmp, rows, centres=1):
        """A folder as after the last step of MCPB.py with one bond per contact of the first atoms."""
        work = Path(tmp, 'MCPB_setup')
        work.mkdir()
        (work / 'input.xyz').write_text(written(rows))
        xyz = XYZ(*radii_files())
        xyz.prepareMCPB(str(work / 'input.xyz'))
        labels = [f'mol.{int(line[22:26])}.{line[12:16].strip()}'
                  for line in (work / 'Full_PDB.pdb').read_text().splitlines() if line.startswith('HETATM')]
        order = [atom for group in xyz.connected for atom in group]
        label = {i: labels[order.index(i)] for i in range(len(rows))}
        bonds = [(label[m], label[i]) for m in range(centres)
                 for i in sorted(range(centres, len(rows)), key=order.index) if xyz.Dmat[m, i] < 2.7]
        (work / 'LIG_tleap.in').write_text('mol = loadpdb LIG_mcpbpy.pdb\n' + ''.join(
            f'bond {metal} {atom}\n' for metal, atom in bonds) + 'quit\n')
        return work, [atom for _, atom in bonds]

    def test_leap_keeps_every_ligand(self):
        """LEaP makes eight bonds per atom. It would drop the last ones, here the chlorides, without an error."""
        chlorides = [('Cl', 2.4 * np.cos(a), 2.4 * np.sin(a), 0) for a in (0, 2.1)]
        with TempDir() as tmp:
            work, bound = self.leap_input(tmp, [('Zr', 0, 0, 0), *ring(2.2), *ring(-2.3), *chlorides])
            self.assertEqual(len(bound), 12)
            message, result = printed(make_room, work)
            self.assertTrue(result)
            lines = (work / 'LIG_tleap.in').read_text().splitlines()
            self.assertEqual((lines[0], lines[-1]), ('mol = loadpdb LIG_mcpbpy.pdb', 'quit'))
            kept = [line.split()[2] for line in lines if line.startswith('bond')]
            left = {residue: sorted(int(atom.split('.C')[1]) for atom in {*bound} - {*kept}
                                    if atom.startswith(f'mol.{residue}.')) for residue in (2, 3)}
            self.assertEqual([len(kept), len(left[2]), len(left[3])], [8, 2, 2])
            for first, last in left.values():  # every atom without a bond is between two that have one
                self.assertIn(last - first, (2, 3))
            self.assertEqual(sum('Cl' in atom or 'CL' in atom for atom in kept), 2)
            self.assertEqual(message.count('-C'), 4)
            self.assertEqual(printed(make_room, work), ('', True))  # nothing left to do on a restart

    def test_leap_without_room_for_every_ligand(self):
        corners = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * 1.35
        fluorides = [('F', *x) for x in (*corners, (0, 0, 2.4))]
        with TempDir() as tmp:
            work, bound = self.leap_input(tmp, [('La', 0, 0, 0), *fluorides])
            before = (work / 'LIG_tleap.in').read_text()
            message, result = printed(make_room, work)
            self.assertFalse(result)
            self.assertIn('LA has 9 bonds, but LEaP makes at most 8', message)
            self.assertEqual((work / 'LIG_tleap.in').read_text(), before)
        for ligands, warned in ((fluorides, True), (fluorides[1:], False)):
            message, _ = printed(warn_early, perceived(('La', 0, 0, 0), *ligands), 'a.xyz')
            self.assertEqual('La1 of a.xyz has 9 bonds' in message, warned)

    def test_leap_makes_one_bond_per_hydrogen(self):
        """The hydrogen atom of a methyl group near the metal keeps its bond to carbon."""
        with TempDir() as tmp:
            work, bound = self.leap_input(tmp, [
                ('W', 0, 0, 0), ('C', 2.1, 0, 0), ('H', 1.4, 1.0, 0), ('H', 2.8, 0.1, 0.8), ('H', 2.8, 0.1, -0.8),
                ('H', -1.7, 0, 0)])
            before = (work / 'LIG_tleap.in').read_text().splitlines()
            message, result = printed(make_room, work)
            self.assertTrue(result)
            after = (work / 'LIG_tleap.in').read_text().splitlines()
            self.assertEqual([line.split()[2] for line in before if line not in after],
                             [atom for atom in bound if atom.startswith('mol.2.H')])
            self.assertIn('only one bond per hydrogen atom', message)

    def test_hydrogen_atoms_of_silicon_keep_their_bonds(self):
        """Silicon is a residue of its own, so its bonds to hydrogen are in the input of LEaP as well."""
        silyl = [('Si', 2.38, 0, 0), *(('H', 2.9, 1.39 * np.cos(a), 1.39 * np.sin(a)) for a in (0, 2.094, 4.189))]
        with TempDir() as tmp:
            work, _ = self.leap_input(tmp, [('Co', 0, 0, 0), *silyl])
            leap = work / 'LIG_tleap.in'
            names = [f'mol.{int(line[22:26])}.{line[12:16].strip()}' for line in (work / 'Full_PDB.pdb')
                     .read_text().splitlines() if line.startswith('HETATM')]
            silicon, *hydrogens = [name for symbol in ('SI', 'H') for name in names if name.split('.')[2].startswith(symbol)]
            leap.write_text(leap.read_text().replace('quit', ''.join(
                f'bond {silicon} {name}\n' for name in hydrogens) + 'quit'))
            before = leap.read_text()
            self.assertEqual((before.count('bond'), len(hydrogens)), (4, 3))
            self.assertEqual(printed(make_room, work), ('', True))
            self.assertEqual(leap.read_text(), before)

    def test_limits_of_mcpb_are_named_before_the_qm_calculations(self):
        """It stops at a molecule without a metal, and it has 36 names for atoms bound to metals."""
        dioxide = [('C', 9, 0, 0), ('O', 10.16, 0, 0), ('O', 7.84, 0, 0)]
        chlorides = [('Cl', 2.2, 0, 0), ('Cl', -2.2, 0, 0)]
        message, _ = printed(warn_early, perceived(('Zn', 0, 0, 0), *chlorides, *dioxide), 'a.xyz')
        self.assertIn('C4, O5, O6 of a.xyz have no bond to a metal', message)
        self.assertEqual(printed(warn_early, perceived(('Zn', 0, 0, 0), *chlorides), 'a.xyz')[0], '')
        self.assertEqual(printed(warn_early, perceived(*dioxide), 'a.xyz')[0], '')
        # MCPB.py binds N, O, S and halogens within 2.8 A itself.
        for length, warned in ((2.6, False), (2.9, True)):
            thiocyanate = [('N', 0, length, 0), ('C', 0, length + 1.17, 0), ('S', 0, length + 2.8, 0)]
            message, _ = printed(warn_early, perceived(('Ni', 0, 0, 0), *chlorides, *thiocyanate), 'a.xyz')
            self.assertEqual('N4, C5, S6 of a.xyz have no bond' in message, warned)
        corners = [(1.3, 1.3, 1.3), (-1.3, -1.3, 1.3), (-1.3, 1.3, -1.3), (1.3, -1.3, -1.3)]
        for count, warned in ((9, False), (10, True)):
            rows = [(element, x + 9 * n, y, z) for n in range(count) for element, places in (
                ('Zn', [(0, 0, 0)]), ('Cl', corners)) for x, y, z in places]
            message, _ = printed(warn_early, perceived(*rows), 'a.xyz')
            self.assertEqual('names for 36 atoms bound to metals, but would need 40 for a.xyz' in message, warned)

    def test_rings_give_way_before_single_atoms(self):
        """Six atoms of an arene, a hydride and three phosphines, as in many ruthenium catalysts."""
        near = [{(i + 1) % 6, (i - 1) % 6} for i in range(6)] + [set() for _ in range(4)]
        self.assertEqual(surplus({i: 2.2 for i in range(8)}, near), [])
        first, second = surplus({i: 2.2 + 0.01 * (i == 4) for i in range(10)}, near)
        self.assertEqual(first, 4)
        self.assertIn(second, (0, 2))
        self.assertIsNone(surplus({i: 2.2 for i in range(9)}, [set() for _ in range(9)]))

    def test_dropped_bonds_stop_the_job(self):
        with TempDir() as tmp:
            Path(tmp, 'tleap.log').write_text('')
            amber = amberInterface(tmp)
            log = 'Bond: maximum coordination exceeded on .R<D1 4>.A<O2 7>\n'
            for text, status in (('', 1), (2 * log, 0)):
                with patch('subprocess.run', side_effect=lambda *a, **k: Path(tmp, 'tleap.log').write_text(text)
                           and None or Mock(returncode=0)), patch('PyConSolv.interfaces.amber.Parmed'):
                    message, result = printed(amber.runTleap)
                self.assertEqual(result, status)
                self.assertEqual('LEaP has left out bonds' in message, not status)
            self.assertIn('O2 of D1', message)

    def test_neighbours_of_a_donor_are_not_bound(self):
        """The largest radii of these metals in the table would reach the second carbon atom of an alkyl ligand."""
        angle = np.radians(105)
        for metal, length in (('Au', 2.05), ('Ag', 2.12), ('Cd', 2.15)):
            second = length - 1.5 * np.cos(angle), 1.5 * np.sin(angle), 0
            xyz = perceived((metal, 0, 0, 0), ('Cl', -2.3, 0, 0), ('C', length, 0, 0), ('C', *second))
            self.assertLess(xyz.Dmat[0, 3], 2.95)
            self.assertEqual(xyz.metalBonds, ['0 @Cl1 1', '0 @C2 2'], metal)

    def test_bromine_is_a_ligand_like_the_other_halogens(self):
        """It was in the list of metals, so that bromides and molecules with bromine fell to pieces."""
        ammonia = [(element, x, y, z) for sx, sy in ((-1, 0), (0, -1)) for element, x, y, z in (
            ('N', 2.05 * sx, 2.05 * sy, 0), ('H', 2.4 * sx + 0.95 * sy, 2.4 * sy + 0.95 * sx, 0),
            ('H', 2.4 * sx - 0.47 * sy, 2.4 * sy - 0.47 * sx, 0.82), ('H', 2.4 * sx - 0.47 * sy, 2.4 * sy - 0.47 * sx, -0.82))]
        xyz = perceived(('Pt', 0, 0, 0), ('Br', 2.45, 0, 0), ('Br', 0, 2.45, 0), *ammonia)
        self.assertEqual([len(group) for group in xyz.connected], [1, 1, 1, 4, 4])
        self.assertEqual(sorted(bond.split()[1] for bond in xyz.metalBonds), ['@Br1', '@Br2', '@N3', '@N7'])
        corner = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
        xyz = perceived(('C', 0, 0, 0), ('Br', *(1.94 * corner[0])), *(('H', *(1.09 * u)) for u in corner[1:]))
        self.assertEqual(([len(group) for group in xyz.connected], xyz.metalBonds), ([5], []))

    def test_silicon_arsenic_and_selenium_have_covalent_bonds(self):
        """The radius of the selenide ion reached the hydrogen atoms of a methyl group and other ligands."""
        methyl = [(element, *np.add((1.7, side * 1.5, 0.35), shift)) for side in (1, -1) for element, shift in (
            ('C', (0, 0, 0)), ('H', (1.0, 0, 0.4)), ('H', (-0.4, side * 1.0, 0.2)), ('H', (-0.2, side * 0.2, -1.05)))]
        # A selenium ligand SeMe2 at platinum with two chlorides next to it, 3.2 A from selenium
        turned = [(element, 2.45 + z, y, x - 0.6) for element, x, y, z in methyl]
        xyz = perceived(('Pt', 0, 0, 0), ('Se', 2.45, 0, 0), ('Cl', 0, 2.3, 0), ('Cl', 0, -2.3, 0), *turned)
        bonds = {frozenset(map(int, bond.split()[::2])) for bond in xyz.metalBonds}
        self.assertEqual(bonds, {frozenset(pair) for pair in ((0, 1), (0, 2), (0, 3), (1, 4), (1, 8))})
        for element, length in (('Si', 2.35), ('As', 2.45), ('Se', 2.35)):  # bonds between two of them
            self.assertEqual(perceived((element, 0, 0, 0), (element, 0, 0, length)).metalBonds, [f'0 @{element}1 1'])

    def test_boron_has_bonds(self):
        """Its radius was missing in the table, so that every ligand with boron fell to pieces."""
        corner = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
        for partner, length in (('F', 1.40), ('H', 1.24), ('C', 1.65), ('N', 1.55)):
            xyz = perceived(('B', 0, 0, 0), *((partner, *(length * u)) for u in corner))
            self.assertEqual([len(group) for group in xyz.connected], [5], partner)

    def test_boron_is_named_before_the_qm_calculations(self):
        for element, shown in (('B', True), ('Br', False)):
            with self.subTest(element), TempDir() as tmp:
                Path(tmp, 'input.xyz').write_text(f'2\n\n{element} 0 0 0\nH 0 0 1.2\n')
                conf = PyConSolv.__new__(PyConSolv)
                conf.inputpath, conf.restart, conf.fragment_full, conf.regional_models = tmp, 0, False, []
                conf.db_file, conf.db_metal_file = radii_files()
                with patch.multiple(conf, startInfo=Mock(), checkRestart=Mock(), setup=Mock(return_value=1),
                                    run_qm=Mock(return_value=0)):
                    text, result = printed(conf.run)
                self.assertEqual(result, 0)
                self.assertEqual('GAFF has no parameters for boron' in text, shown)
