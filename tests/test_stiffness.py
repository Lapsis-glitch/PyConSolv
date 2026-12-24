"""Which terms without a force constant does nothing hold? See PyConSolv.misc.stiffness."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from PyConSolv.misc.frcmod_merge import check_region_frcmod
from PyConSolv.misc.stiffness import missing_constants
from tests.helpers import write_site


def ring(height, atoms=5):
    """Cyclopentadienyl with its hydrogen atoms."""
    angle = 2 * np.pi * np.arange(atoms) / atoms
    return [(element, radius * np.cos(a), radius * np.sin(a), height)
            for element, radius in (('C', 1.21), ('H', 2.29)) for a in angle]


class TestMissingConstants(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.site = Path(temp.name)

    def write(self, *args, zero=(), **kwargs):
        """Force constants of zero, as MCPB.py writes them for negative ones."""
        terms = write_site(self.site, *args, **kwargs)
        self.assertEqual({*zero} - {*terms} - {'-'.join(t.split('-')[::-1]) for t in terms}, set())
        write_site(self.site, *args, constants=dict.fromkeys(zero, 0.0), **kwargs)
        return terms

    def test_bonds_hold_a_ring(self):
        """The Hessian often gives negative constants for the angles within such a ligand."""
        metal, chloride = [('Ti', 0, 0, 0)], [('Cl', 0, 0, -2.3)]
        terms = self.write(metal, [ring(2.05), chloride])
        inner = [t for t in terms if t.startswith('M1-Y') and t.count('-') == 2]
        self.assertEqual(len(inner), 15)  # two carbon atoms and one hydrogen atom next to each of the five
        self.write(metal, [ring(2.05), chloride], zero=inner)
        self.assertEqual(missing_constants(self.site), [])
        check_region_frcmod(self.site)

        # Nothing keeps the chloride below the ring.
        outer = [f'Y{i}-M1-Y6' for i in range(1, 6)]
        self.write(metal, [ring(2.05), chloride], zero=outer)
        self.assertEqual(missing_constants(self.site), outer)
        with self.assertRaisesRegex(ValueError, 'Y1-M1-Y6, .*: no force constant.*negative constant'):
            check_region_frcmod(self.site)
        # Two of these angles are enough.
        self.write(metal, [ring(2.05), chloride], zero=outer[2:])
        self.assertEqual(missing_constants(self.site), [])

    def test_bonds_that_leap_has_no_room_for_do_not_hold(self):
        """With a single bond, a ring can tip over. The input of LEaP tells which bonds are left."""
        inner = [t for t in self.write([('Ti', 0, 0, 0)], [ring(2.05)]) if t.startswith('M1-Y') and t.count('-') == 2]
        self.write([('Ti', 0, 0, 0)], [ring(2.05)], zero=inner)
        self.assertEqual(missing_constants(self.site), [])
        (self.site / 'LIG_tleap.in').write_text('bond mol.1.TI1 mol.2.C2\n')
        self.assertIn('M1-Y1-h', missing_constants(self.site))

    def test_iodide_next_to_a_chelate(self):
        """In copper(I) complexes, both angles of the iodide can have negative constants."""
        def bite(sign):
            return 'N', 1.35 * sign, 1.55, 0

        ligand = [bite(1), bite(-1), ('C', 0.72, 2.75, 0), ('C', -0.72, 2.75, 0)]
        args = [('Cu', 0, 0, 0)], [ligand, [('I', 0, -2.5, 0)]]
        self.write(*args, zero=['Y1-M1-Y3', 'Y2-M1-Y3'])
        self.assertEqual(missing_constants(self.site), ['Y1-M1-Y3', 'Y2-M1-Y3'])

    def test_groups_that_turn_about_a_straight_axis(self):
        """GAFF has no torsion terms about a triple bond, so the methyl group of an alkyne can turn away."""
        carbon = [('C', 2.0, 0.63, 0), ('C', 2.0, -0.63, 0)]
        methyl = [('C', 2.65, 1.95, 0), *(('H', 2.65 + a, 2.4 + b, c) for a, b, c in (
            (1.0, 0.0, 0.3), (-0.4, 0.5, 0.8), (-0.4, 0.4, -0.9)))]
        args = [('W', 0, 0, 0)], [[*carbon, ('H', 2.45, -1.6, 0), *methyl]]
        self.write(*args)
        self.assertEqual(missing_constants(self.site), [])
        self.write(*args, zero=['M1-Y1-c'])
        self.assertEqual(missing_constants(self.site), ['M1-Y1-c'])
        # A carbonyl ligand has only this angle. It can bend in two directions.
        args = [('W', 0, 0, 0)], [[('C', 2.0, 0, 0), ('O', 3.15, 0, 0)], [('C', -2.0, 0, 0), ('O', -3.15, 0, 0)]]
        self.write(*args, zero=['M1-Y1-o'])
        self.assertEqual(missing_constants(self.site), ['M1-Y1-o'])

    def test_bond_without_a_constant(self):
        args = [('Zn', 0, 0, 0)], [[('Cl', 2.2, 0, 0)], [('Cl', -2.2, 0, 0)]]
        self.write(*args, zero=['M1-Y2'])
        self.assertEqual(missing_constants(self.site), ['M1-Y2'])

    def test_second_metal_has_the_name_of_a_donor(self):
        """MCPB.py calls a metal Y1 if it is bound to another one."""
        half = [[('C', 0, sign * 1.85, 0)] for sign in (1, -1)]
        other = [[('C', 2.9, 0, sign * 1.85)] for sign in (1, -1)]
        args = [('Mn', 0, 0, 0), ('Mn', 2.9, 0, 0)], half + other
        terms = self.write(*args, reach=3.0)
        self.assertIn('M1-Y1', terms)
        self.write(*args, reach=3.0, zero=['M1-Y1-Y4', 'M1-Y1-Y5', 'Y4-Y1-Y5'])
        self.assertEqual(missing_constants(self.site), ['M1-Y1-Y4', 'M1-Y1-Y5', 'Y4-Y1-Y5'])


if __name__ == '__main__':
    unittest.main()
