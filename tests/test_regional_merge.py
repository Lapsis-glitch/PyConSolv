"""Regression cases for mapping independent metal fits into one topology."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import parmed as pmd

from PyConSolv.interfaces.charmm import CharmmInterface
from PyConSolv.interfaces.fftk import HA_BOHR2_TO_KCAL_ANG2, seminarioAngle
from PyConSolv.misc.frcmod_merge import check_region_frcmod, fill_straight, merge_regions_frcmod, missing_constants
from PyConSolv.misc.inputparser import XYZ
from PyConSolv.misc.regions import RegionPlanner
from tests.helpers import REFERENCE, TESTFILES, radii_files


def geometry(path):
    xyz = XYZ(*radii_files())
    xyz.readXYZ(path)
    return xyz


def hessian(path, n, k):
    """Distinguishable isotropic spring networks in ORCA Hessian format."""
    matrix = k * np.kron(n * np.eye(n) - np.ones((n, n)), np.eye(3))
    with path.open('w') as stream:
        print('$hessian', 3*n, sep='\n', file=stream)
        for i in range(0, 3*n, 5):
            print(*range(i, min(i + 5, 3*n)), file=stream)
            for j, row in enumerate(matrix):
                print(j, *row[i:i+5], file=stream)
        print('$end', file=stream)
    return path


class TestRegionalCharmm(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.iface = CharmmInterface(temp.name)

    def test_diplatinum_chain_with_mm_only_linker(self):
        planner = RegionPlanner(Path(TESTFILES, 'diplatinum.xyz'))
        types = [{'N': 'NG', 'H': 'HG', 'Cl': 'CLA', 'C': 'CG', 'Pt': 'MPT'}[el]
                 for el in planner.atoms]
        types[planner.metals[1]] = 'MPT2'
        bonds = [(i, j) for i, row in enumerate(planner.links) for j in row if i < j]
        jobs = []
        for i, region in enumerate(planner.plan(radius=2)):
            self.assertEqual(region.indices.count(None), 1)
            path = self.root / f'part{i}.xyz'
            path.write_text(region.xyz)
            local = geometry(path)
            hess = hessian(path.with_suffix('.hess'), len(local.atoms), 0.02*(i+1))
            jobs.append((hess, local, region.indices))
        self.assertEqual(len(jobs), 2)
        self.iface.fitMetalRegions(planner, types, bonds, planner.metals, jobs[::-1])
        self.assertEqual(len(self.iface.rtf_files), 1)
        self.assertEqual(len(self.iface.prm_files), 2)  # one fit and the full-system torsions
        params = pmd.charmm.CharmmParameterSet(*self.iface.rtf_files, *self.iface.prm_files)
        self.assertEqual(set(params.atom_types_str), {'MPT', 'MPT2'})
        for i, metal in enumerate(('MPT', 'MPT2'), 1):
            self.assertAlmostEqual(params.bond_types[metal, 'NG'].k,
                                   0.01 * i * HA_BOHR2_TO_KCAL_ANG2, places=3)
            self.assertGreater(params.angle_types[metal, 'NG', 'CG'].k, 0)
            self.assertGreater(params.angle_types['CLA', metal, 'CLA'].k, 0)
            # Last carbon is outside the QM model. The cap must not replace it.
            self.assertIn((metal, 'NG', 'CG', 'CG'), params.dihedral_types)
        self.assertNotIn(('MPT', 'MPT2'), params.bond_types)
        self.assertNotIn(('CG', 'CG'), params.bond_types)

    def test_linear_bending_ignores_stretch_and_is_rotation_invariant(self):
        coords = np.array([[-1., 0, 0], [0, 0, 0], [1., 0, 0]])
        # Axial stiffness 0.5, transverse values 0.01 and 0.03. With equal
        # unit-length bonds in series the expected CHARMM K is 0.02/4.
        springs = np.diag([0.5, 0.01, 0.03])
        rotation, _ = np.linalg.qr(np.array([[1., 2, 1], [1, 0, 2], [1, 1, 3]]))
        for transform in (np.eye(3), rotation):
            hess = np.kron([[1, -1, 0], [-1, 2, -1], [0, -1, 1]],
                           transform.T @ springs @ transform)
            force, target = seminarioAngle(hess, coords @ transform, 0, 1, 2)
            self.assertAlmostEqual(force, 0.005 * HA_BOHR2_TO_KCAL_ANG2)
            self.assertAlmostEqual(target, 180, places=5)

    def test_recorded_cisplatin_hessians_with_reordered_full_system(self):
        freq = Path(REFERENCE, 'orca_calculations/freq')
        local = geometry(freq / 'input.xyz')
        full = SimpleNamespace(atoms=np.repeat(local.atoms, 2))
        types = ['MPT', 'MPT2'] + [kind for kind in ('NA', 'HA', 'HA', 'HA', 'NB',
                                                     'HB', 'HB', 'HB', 'CLA', 'CLB') for _ in range(2)]
        pairs = [(0, 1), (0, 5), (0, 9), (0, 10), (1, 2), (1, 3), (1, 4), (5, 6), (5, 7), (5, 8)]
        bonds = [(2*a+i, 2*b+i) for a, b in pairs for i in (0, 1)]
        jobs = [(freq / 'orca_freq.hess', local, list(range(i, 22, 2))) for i in (1, 0)]
        self.iface.fitMetalRegions(full, types, bonds, [0, 1], jobs)
        params = pmd.charmm.CharmmParameterSet(*self.iface.rtf_files, *self.iface.prm_files)
        for metal in ('MPT', 'MPT2'):
            self.assertAlmostEqual(params.bond_types[metal, 'NA'].req, 2.0701, places=4)
            self.assertAlmostEqual(params.bond_types[metal, 'CLB'].req, 2.3505, places=4)
            self.assertTrue(90 < params.bond_types[metal, 'NA'].k < 120)
            self.assertAlmostEqual(params.angle_types['NA', metal, 'NB'].theteq, 92.23, places=2)

    def test_fail_before_writing_for_incomplete_or_cross_region_terms(self):
        full = SimpleNamespace(atoms=['Fe', 'N', 'C', 'N', 'Fe'])
        part = SimpleNamespace(atoms=['Fe', 'N'], coords=np.array([[0, 0, 0], [2, 0, 0]]))
        path = hessian(self.root / 'part.hess', 2, 0.01)
        types = ['MFE', 'NG', 'CG', 'NG', 'MFE2']
        jobs = [(path, part, [0, 1]), (path, part, [4, 3])]
        bonds = [(0, 1), (3, 4)]
        for regions, extra, error in [
            (jobs[:1], [], 'Each metal'),
            (jobs * 2, [], 'overlapping'),
            (jobs, [(1, 2)], 'excludes'),   # missing end of Fe-N-C angle
            (jobs, [(1, 3)], 'excludes'),   # angle split across QM jobs
            (jobs, [(0, 3)], 'excludes'),   # bond split across QM jobs
            (jobs[:1] + [(hessian(self.root / 'bad.hess', 3, 0.01), part, [4, 3])], [], 'Hessian')
        ]:
            with self.assertRaisesRegex(ValueError, error):
                self.iface.fitMetalRegions(full, types, bonds + extra, [0, 4], regions)
            self.assertFalse(list(self.root.glob('*.prm')))
            self.assertFalse(list(self.root.glob('*.rtf')))


class TestRegionalAmber(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.full = Path(temp.name)
        # Fe-N-C-(MM)-C-N-Fe. MCPB puts both metals first, then the donors
        # in reverse order. Both independent jobs use the labels M1 and Y1.
        (self.full / 'input.xyz').write_text('7\nfull\nFe\nN\nC\nC\nC\nN\nFe\n')
        (self.full / 'Connections_old').write_text('0 6 5 1 4 3 2')
        (self.full / 'LIG_standard.fingerprint').write_text(
            '1-FE-FE 1 FE -> M1\n2-FE-FE 2 FE -> M2\n3-L-N 3 n3 -> Y1\n3-L-N 4 n3 -> Y2\n')
        self.target = self.full / 'LIG_mcpbpy.frcmod'
        self.blank = ('BOND\nM1-Y2 0 0\nY1-M2 0 0\nc -c  350 1.5\n\nANGL\n'
                      'c -Y2-M1 0 0\nM2-Y1-c  0 0\n\nDIHE\nM1-Y2-c -c  1 0 0 3\n')
        self.target.write_text(self.blank)
        self.jobs = []
        for i, mapping in enumerate(([0, 1, 2, None], [6, 5, 4, None])):
            part = self.full / f'part{i}'
            part.mkdir()
            (part / 'input.xyz').write_text('4\ncapped\nFe\nN\nC\nH\n')
            (part / 'Connections_old').write_text('0 2 1 3')
            (part / 'LIG_standard.fingerprint').write_text('1-FE-FE 1 FE -> M1\n2-L-N 3 n3 -> Y1\n')
            (part / 'LIG_mcpbpy.frcmod').write_text(
                f'BOND\nM1-Y1 {120+i} 2.0\n\nANGL\nM1-Y1-c  {50+i} 110\n')
            self.jobs.append((part, mapping))

    def test_independent_namespaces_and_reversed_terms(self):
        mappings = merge_regions_frcmod(self.jobs[::-1], self.full)
        self.assertEqual(mappings, [{'M1': 'M2', 'Y1': 'Y1'}, {'M1': 'M1', 'Y1': 'Y2'}])
        self.assertEqual(self.target.read_text(),
                         'BOND\nM1-Y2   120 2.0\nY1-M2   121 2.0\nc -c  350 1.5\n\nANGL\n'
                         'c -Y2-M1   50 110\nM2-Y1-c    51 110\n\nDIHE\nM1-Y2-c -c  1 0 0 3\n')

    def test_negative_seminario_constants(self):
        # MCPB.py writes 0.00 for them. The first lines are those of a copper(I) iodide complex.
        site = self.jobs[0][0]
        self.assertIsNone(check_region_frcmod(site))
        (site / 'LIG_mcpbpy.frcmod').write_text(
            'MASS\nM1 63.55 Cu ion\n\nBOND\nM1-Y1   28.7    2.0732    Created by Seminario method\n'
            'ca-Y2  488.0    1.3390\n\nANGL\nY2-M1-Y1   6.80    81.44\nY3-M1-Y1   0.00    139.26\n'
            'Y3-M1-Y2   0.00    139.24\nY1-M1-Y1   0.00    0.00\nM1-Y3-ca    nan    180.00\n'
            'ca-Y1-ca    0.0      117.22\n\nDIHE\nM1-Y1-ca-c3    3       0.00       0.00   3.0\n')
        # MCPB.py writes nan for an angle that is exactly straight.
        self.assertEqual(missing_constants(site), ['Y3-M1-Y1', 'Y3-M1-Y2', 'M1-Y3-ca'])
        with self.assertRaisesRegex(ValueError, 'M1-Y3-ca: nan'):
            check_region_frcmod(site)
        (site / 'LIG_mcpbpy.frcmod').write_text((site / 'LIG_mcpbpy.frcmod').read_text().replace('nan', '9.5'))
        with self.assertRaisesRegex(ValueError, 'Y3-M1-Y1, Y3-M1-Y2: no force constant.*negative constant'):
            check_region_frcmod(site)

    def test_ligands_bound_through_neighbouring_atoms(self):
        """Their bonds hold the angles within them, and one constant holds each pair of ligands."""
        site = self.jobs[0][0]
        bonds = 'BOND\n' + ''.join(f'M1-{t}   60.0    2.3\n' for t in ('Y1', 'Y2', 'Z1', 'Y3')) + (
            'Y1-Y2  400.0   1.42\nY2-Z1  400.0   1.42\n\nANGL\n')
        angles = {'M1-Y1-Y2': 0, 'Y1-M1-Z1': 0, 'Y1-Y2-Z1': 60, 'Y3-M1-Y1': 0, 'Y2-M1-Y3': 12.5, 'Z1-M1-Y3': 0,
                  'M1-Y2-hc': 20}
        for changed, missing in (({}, []), ({'M1-Y2-hc': 0}, ['M1-Y2-hc']),
                                 ({'Y2-M1-Y3': 0}, ['Y3-M1-Y1', 'Y2-M1-Y3', 'Z1-M1-Y3'])):
            with self.subTest(changed):
                (site / 'LIG_mcpbpy.frcmod').write_text(
                    bonds + ''.join(f'{types}   {k:.2f}   75.0\n' for types, k in {**angles, **changed}.items()))
                self.assertEqual(missing_constants(site), missing)
                if missing:
                    self.assertRaises(ValueError, check_region_frcmod, site)
                else:
                    check_region_frcmod(site)

    def test_names_of_more_than_nine_donors(self):
        """After Y9, MCPB.py continues with Z1. Sandwich complexes with --fragment failed because of this."""
        donors = [*(f'Y{i}' for i in range(1, 10)), 'Z1']
        atoms = ''.join(f'{i}-L-N{i} {i} n3 -> {name}\n' for i, name in enumerate(donors, 2))
        for folder in (self.jobs[0][0], self.full):
            (folder / 'input.xyz').write_text('11\n\nFe\n' + 'N\n' * 10)
            (folder / 'Connections_old').write_text(' '.join(map(str, range(11))))
            (folder / 'LIG_standard.fingerprint').write_text('1-FE-FE 1 FE -> M1\n' + atoms)
        (self.jobs[0][0] / 'LIG_mcpbpy.frcmod').write_text(
            'BOND\n' + ''.join(f'M1-{name}  {50 + i} 2.0\n' for i, name in enumerate(donors)) + '\nANGL\n')
        self.target.write_text('BOND\n' + ''.join(f'M1-{name}  0 0\n' for name in donors) + '\nANGL\n')
        types, = merge_regions_frcmod([(self.jobs[0][0], list(range(11)))], self.full)
        self.assertEqual(types['Z1'], 'Z1')
        self.assertIn('M1-Z1   59 2.0', self.target.read_text())

    def test_straight_angle_gets_a_constant(self):
        """MCPB.py writes nan. The energy here is k (theta - 180)^2, with the angles in both planes."""
        site, k, (r, s) = self.jobs[0][0], 40.0, (2.3, 2.0)
        x = np.array([[0, 0, 0], [0, 0, r], [0, 0, -s]])
        hessian = np.zeros((9, 9))
        for axis in (0, 1):
            bend = np.zeros(9)
            bend[[axis, 3 + axis, 6 + axis]] = -1 / r - 1 / s, 1 / r, 1 / s
            hessian += 2 * k * np.outer(bend, bend)
        (site / 'input.xyz').write_text('3\n\nHg 0 0 0\nCl 0 0 2.3\nCl 0 0 -2.0\n')
        (site / 'Connections_old').write_text('0 2 1')
        (site / 'LIG_standard.fingerprint').write_text(
            '1-HG-HG 1 HG -> M1\n2-B-CL0 2 Cl -> Y1\n3-C-CL1 3 Cl -> Y2\nLINK 1-HG 2-CL0\nLINK 1-HG 3-CL1\n')
        (site / 'LIG_mcpbpy.frcmod').write_text(
            'BOND\nM1-Y1  90.0  2.0\nM1-Y2  80.0  2.3\n\nANGL\nY1-M1-Y2    nan    180.00\n')
        with patch('PyConSolv.interfaces.fftk.parseOrcaHessian', return_value=hessian / HA_BOHR2_TO_KCAL_ANG2):
            fill_straight(site, site)
        self.assertIn('Y1-M1-Y2   40.00    180.00 ', (site / 'LIG_mcpbpy.frcmod').read_text())
        check_region_frcmod(site)

    def test_missing_full_system_terms_rejected_before_update(self):
        for line, error in [('M1-Y2 0 0', 'donor bonds'), ('M2-Y1-c  0 0', 'angles')]:
            invalid = self.blank.replace(line, '')
            self.target.write_text(invalid)
            with self.assertRaisesRegex(ValueError, error):
                merge_regions_frcmod(self.jobs, self.full)
            self.assertEqual(self.target.read_text(), invalid)

    def test_invalid_fits_leave_template_untouched(self):
        for jobs, error in [(self.jobs[:1], 'sites differ'), (self.jobs*2, 'overlapping'),
                            ([(self.jobs[0][0], [0, 2, 1, None])], 'element mapping')]:
            with self.assertRaisesRegex(ValueError, error):
                merge_regions_frcmod(jobs, self.full)
            self.assertEqual(self.target.read_text(), self.blank)
        source = self.jobs[0][0] / 'LIG_mcpbpy.frcmod'
        original = source.read_text()
        for change, error in [
            (original.replace('50', 'nan'), 'Invalid fragment'),
            (original.replace('110', '191'), 'Invalid fragment'),
            (original.replace('M1-Y1 120', 'M2-Y1 120'), 'Unmapped'),
            (original.replace('Y1-c', 'Y2-c'), 'Unmapped'),
            (original + 'c -Y1-M1 5 110\n', 'Conflicting'),
            (original.split('ANGL')[0], 'No fragment parameters')
        ]:
            source.write_text(change)
            with self.assertRaisesRegex(ValueError, error):
                merge_regions_frcmod(self.jobs, self.full)
            self.assertEqual(self.target.read_text(), self.blank)
