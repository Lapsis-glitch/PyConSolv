"""Cross-check XYZ, PDB, MCPB and RESP atom identities without external executables."""
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from PyConSolv.ConfGen import PyConSolv
from PyConSolv.interfaces.amber import amberInterface, warn_unbound
from PyConSolv.misc.inputparser import XYZ, missing_bonds
from tests.helpers import TempDir, radii_files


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

    def test_mcpb_failure_is_reported(self):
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


def perceived(*rows):
    """The bonds that the pipeline sees between these atoms, each given as element, x, y and z."""
    with TempDir() as tmp:
        path = Path(tmp, 'input.xyz')
        path.write_text(f'{len(rows)}\n\n' + ''.join('%s %.6f %.6f %.6f\n' % tuple(row) for row in rows))
        xyz = XYZ(*radii_files())
        xyz.prepareInput(str(path))
        return xyz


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

    def test_counterion_stays_free(self):
        xyz = perceived(('Zn', 0, 0, 0), ('Cl', 2.2, 0, 0), ('Cl', -2.2, 0, 0), ('I', 0, 0, 3.4))
        self.assertEqual(xyz.metalBonds, ['0 @Cl1 1', '0 @Cl2 2'])
        self.assertEqual(xyz.addedBonds, {})
        bonds = missing_bonds(xyz.atoms, xyz.coords, [(0, 1), (0, 2)])
        self.assertEqual({pair: usual for pair, (_, usual) in bonds.items()}, {(0, 3): False})

    def test_other_missing_bonds_are_named_with_their_remedy(self):
        """Some carbon atoms of a slightly tilted cyclopentadienyl ligand are closer than others."""
        angle, tilt = 2 * np.pi * np.arange(5) / 5, np.radians(5)
        ring = np.c_[np.cos(angle), np.sin(angle), 0 * angle]
        turn = np.array([[np.cos(tilt), 0, np.sin(tilt)], [0, 1, 0], [-np.sin(tilt), 0, np.cos(tilt)]])
        table = XYZ(*radii_files())
        height = [0, 0, np.sqrt((table.metalRadius['ZR'] + table.db['C'])**2 - 1.21**2)]  # at the limit
        carbon, hydrogen = 1.21 * ring @ turn.T + height, 2.29 * ring @ turn.T + height
        rows = [('Zr', 0, 0, 0), *(('C', *x) for x in carbon), *(('H', *x) for x in hydrogen)]
        rows += [('Cl', 2 * np.cos(a), 2 * np.sin(a), -1.4) for a in (0, 2.1, 4.2)]
        with TempDir() as tmp:
            work = Path(tmp)
            (work / 'input.xyz').write_text(f'{len(rows)}\n\n' + ''.join('%s %f %f %f\n' % row for row in rows))
            xyz, amber = XYZ(*radii_files()), amberInterface(str(work))
            xyz.prepareMCPB(str(work / 'input.xyz'))
            self.assertEqual(xyz.addedBonds, {})
            xyz.writeConnections(str(work))
            xyz.writeMetalConnections(str(work))
            connections, fingerprint = work / 'metalConnections', work / 'LIG_standard.fingerprint'
            pairs = [line.split() for line in connections.read_text().splitlines()]
            found = [name for _, name, _ in pairs if name[1] == 'C' and name[2] != 'l' and name[2] != 'L']
            self.assertIn(len(found), range(1, 5))
            fingerprint.write_text(''.join(f'LINK {int(a) + 1}-ZR {int(b) + 1}-{name[1:]}\n' for a, name, b in pairs))
            (work / 'input.in').write_text('')
            self.assertTrue(amber.checkMCPBBonds(work))

            with patch('builtins.print') as show:
                warn_unbound(work)
            (message,), _ = show.call_args
            lines = message.split('command:\n')[1].split('\x1b')[0].splitlines()
            self.assertEqual(len(lines), 5 - len(found))

            # The named lines make the next run of MCPB.py add the bonds.
            connections.write_text(connections.read_text() + '\n'.join(lines) + '\n')
            self.assertFalse(amber.checkMCPBBonds(work))
            added = (work / 'input.in').read_text().split()[1::2]
            self.assertEqual(added, [f'1-{int(line.split()[2]) + 1}' for line in lines])
            fingerprint.write_text(fingerprint.read_text() + ''.join(
                'LINK {}-ZR {}-C\n'.format(*pair.split('-')) for pair in added))
            with patch('builtins.print') as show:
                warn_unbound(work)
            show.assert_not_called()

    def test_neighbours_of_a_donor_are_not_bound(self):
        """The largest radii of these metals in the table would reach the second carbon atom of an alkyl ligand."""
        angle = np.radians(105)
        for metal, length in (('Au', 2.05), ('Ag', 2.12), ('Cd', 2.15)):
            second = length - 1.5 * np.cos(angle), 1.5 * np.sin(angle), 0
            xyz = perceived((metal, 0, 0, 0), ('Cl', -2.3, 0, 0), ('C', length, 0, 0), ('C', *second))
            self.assertLess(xyz.Dmat[0, 3], 2.95)
            self.assertEqual(xyz.metalBonds, ['0 @Cl1 1', '0 @C2 2'], metal)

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
                conf.inputpath, conf.restart, conf.fragment_full = tmp, 0, False
                with patch.multiple(conf, startInfo=Mock(), checkRestart=Mock(), setup=Mock(return_value=1),
                                    run_qm=Mock(return_value=0)), patch('builtins.print') as show:
                    self.assertEqual(conf.run(), 0)
                text = ' '.join(str(call.args[0]) for call in show.call_args_list)
                self.assertEqual('GAFF has no parameters for boron' in text, shown)
