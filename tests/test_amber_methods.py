from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import shutil
import unittest
from unittest import mock

import tests  # noqa: F401
from PyConSolv.interfaces.amber import amberInterface, md_programs, warn_md
from PyConSolv.utils.charge import ChargeChanger
from tests.helpers import TempDir, write


class TestAmberInterface(unittest.TestCase):
    def test_input_file_generator_multiple_metals(self):
        with TempDir() as d:
            iface = amberInterface(d)
            iface.inputFileGenerator(['FE', 'CU'], ['B', 'C'])
            with open(os.path.join(d, 'input.in')) as f:
                text = f.read()
            self.assertIn('ion_ids 1 2', text)
            self.assertIn('FE.mol2 CU.mol2', text)
            self.assertIn('B.mol2', text)
            self.assertIn('C.frcmod', text)
            self.assertIn('group_name LIG', text)

    def test_input_file_generator_single_metal_string(self):
        with TempDir() as d:
            iface = amberInterface(d)
            iface.inputFileGenerator('PT', ['B'])
            with open(os.path.join(d, 'input.in')) as f:
                text = f.read()
            self.assertIn('ion_ids 1', text)
            self.assertIn('PT.mol2', text)

    def test_antechamber_success(self):
        with TempDir() as d:
            iface = amberInterface(d)
            with mock.patch('subprocess.run') as run:
                run.return_value = mock.Mock(returncode=0)
                status = iface.antechamber('LIG', 0)
            self.assertEqual(status, 1)
            cmd = run.call_args[0][0][0]
            self.assertIn('antechamber', cmd)
            self.assertIn('LIG.pdb', cmd)
            self.assertIn('LIG.mol2', cmd)

    @unittest.skipUnless(shutil.which('antechamber'), 'needs AmberTools')
    def test_ligand_file_without_an_optimization(self):
        # RESP charges replace those of antechamber, so one AM1 energy is enough.
        reference = Path(__file__).parent / 'TestReference/MCPB_setup'

        def read(file):
            part = dict(entry.split('\n', 1) for entry in Path(file).read_text().split('@<TRIPOS>')[1:])
            atoms = [line.split() for line in part['ATOM'].splitlines() if line.strip()]
            bonds = [line.split()[1:] for line in part['BOND'].splitlines() if line.strip()]
            return [a[:6] for a in atoms], bonds, sum(float(a[-1]) for a in atoms), part['MOLECULE'].split()

        with TempDir() as d:
            shutil.copy(reference / 'B.pdb', d)
            self.assertEqual(amberInterface(d).antechamber('B', 0), 1)
            atoms, bonds, charge, _ = read(Path(d, 'B.mol2'))
            self.assertEqual((atoms, bonds), read(reference / 'B.mol2')[:2])
            self.assertAlmostEqual(charge, 0, delta=0.01)
            self.assertIn('maxcyc=0', Path(d, 'sqm.in').read_text())
            ChargeChanger().change(Path(d, 'B.mol2'), Path(d, 'B1.mol2'), 'B1', [[0.1], [0.2], [-0.4], [0.1]])
            *_, header = read(Path(d, 'B1.mol2'))
            self.assertEqual(header[0], 'B1')
            self.assertEqual(header[-2:], ['RESP', 'Charge'])

    def test_antechamber_failure(self):
        with TempDir() as d:
            iface = amberInterface(d)
            with mock.patch('subprocess.run') as run:
                run.return_value = mock.Mock(returncode=2)
                self.assertEqual(iface.antechamber('LIG', 0), 0)

    def test_runMCPB_builds_command(self):
        with TempDir() as d:
            iface = amberInterface(d)
            write(os.path.join(d, 'input.in'), 'ion_ids 1\n')
            write(os.path.join(d, 'LIG_standard.fingerprint'), '1-FE-FE 1 FE -> M1\n')
            with mock.patch('subprocess.run') as run:
                run.return_value = mock.Mock(returncode=0)
                iface.runMCPB('1')
            cmd = run.call_args[0][0][0]
            self.assertIn('MCPB.py', cmd)
            self.assertIn('-s 1', cmd)

    def test_runParmchk2_builds_command(self):
        with TempDir() as d:
            iface = amberInterface(d)
            with mock.patch('subprocess.run') as run:
                run.return_value = mock.Mock(returncode=0)
                iface.runParmchk2(['ignored', 'LIG'])
            cmd = run.call_args[0][0][0]
            self.assertIn('parmchk2', cmd)
            self.assertIn('LIG.mol2', cmd)

    def test_equilibration_on_the_cpu(self):
        # The box of step 1 changes too much for the GPU code, and step 2 fails.
        for cpus, installed, program in ((4, '/bin/pmemd.MPI', 'mpirun -np 4 pmemd.MPI'),
                                         (4, None, 'pmemd'), (1, '/bin/pmemd.MPI', 'pmemd')):
            commands = []

            def run(command, **kwargs):
                commands.append(command)
                gpu = command.startswith('pmemd.cuda')
                text = b' Periodic box dimensions have changed too much from their initial values' if gpu else None
                failed = '02.in' in command
                return mock.Mock(returncode=int(failed), stdout=b'' if failed else text)

            with TempDir() as d, mock.patch('subprocess.run', run), mock.patch('shutil.which', return_value=installed):
                setup, equilibration = os.path.join(d, 'MCPB_setup'), os.path.join(d, 'equilibration')
                os.mkdir(setup)
                os.mkdir(equilibration)
                self.assertEqual(amberInterface(setup).equilibrate(cpus), 0)
                with open(os.path.join(equilibration, 'restart_equil.sh')) as f:
                    script = f.read().splitlines()
            files = ' -O -i 0{0}.in -o 0{0}.out -p LIG_solv.prmtop -c 0{1}.rst7 -r 0{0}.rst7 -ref 0{1}.rst7'
            self.assertEqual(commands, ['pmemd.cuda' + files.format(1, 0), program + files.format(1, 0),
                                        'pmemd.cuda' + files.format(2, 1)])
            self.assertEqual(script[:3], ['pmemd.cuda' + files.format(2, 1), program + files.format(3, 2),
                                          'pmemd.cuda' + files.format(4, 3)])

    def test_programs_for_the_equilibration(self):
        def programs(cpus, *installed):
            with mock.patch('shutil.which', lambda name: '/bin/' + name if name in installed else None):
                return md_programs(cpus)

        # The GPU code does what it can. Without it, the CPU code does all steps.
        self.assertEqual(programs(4, 'pmemd.cuda', 'pmemd', 'pmemd.MPI'), ('pmemd.cuda', 'mpirun -np 4 pmemd.MPI'))
        self.assertEqual(programs(4, 'pmemd', 'pmemd.MPI'), ('mpirun -np 4 pmemd.MPI',) * 2)
        self.assertEqual(programs(1, 'pmemd', 'pmemd.MPI'), ('pmemd', 'pmemd'))
        self.assertEqual(programs(4, 'pmemd.MPI'), ('mpirun -np 4 pmemd.MPI',) * 2)
        self.assertEqual(programs(4), ('pmemd.cuda', 'pmemd'))

    def test_missing_md_program_is_reported_before_the_qm(self):
        for engine, installed, missing in (('amber', (), True), ('amber', ('pmemd',), False), ('gromacs', (), True),
                                           ('gromacs', ('gmx_mpi',), False), ('openmm', (), False)):
            text = StringIO()
            with mock.patch('shutil.which', lambda name: name if name in installed else None), redirect_stdout(text):
                warn_md(engine)
            self.assertEqual('No MD program of ' + engine.upper() in text.getvalue(), missing)

    def test_missing_ligand_parameters_are_reported(self):
        # parmchk2 output for an alkylidene ligand without its metal, with a dihedral added
        text = ('Remark line goes here\nMASS\n\nBOND\n\nANGLE\n'
                'c3-c1-ha    0.000       0.000   ATTN, need revision\n'
                'c -c3-hc   46.900     108.700   same as c -c3-h1\n\nDIHE\n'
                'X -c -n1-X    1    0.000       180.000           2.000      ATTN, need revision\n')
        for flagged in (True, False):
            def parmchk2(command, shell):
                with open('F.frcmod', 'w') as f:
                    f.write(text if flagged else text.replace('ATTN, need revision', ''))
                return mock.Mock(returncode=0)

            stream = StringIO()
            with TempDir() as d, mock.patch('subprocess.run', parmchk2), redirect_stdout(stream):
                self.assertEqual(amberInterface(d).runParmchk2(['F.pdb', 'F']), 1)
            message = f'no parameters for c3-c1-ha, X -c -n1-X and wrote zeros to {d}/F.frcmod'
            self.assertEqual(message in stream.getvalue(), flagged)
            self.assertEqual('no parameters' in stream.getvalue(), flagged)

    def test_tleap_no_metal_writes_file(self):
        with TempDir() as d:
            iface = amberInterface(d)
            iface.tleapNoMetal(d, name='LIG')
            with open(os.path.join(d, 'LIG_tleap.in')) as f:
                text = f.read()
            self.assertIn('source leaprc.gaff', text)
            self.assertIn('loadmol2', text)

    def test_tleap_no_metal_solv_writes_box_size(self):
        with TempDir() as d:
            iface = amberInterface(d)
            iface.defaultbox = 15
            iface.tleapNoMetalSolv(d, name='LIG')
            with open(os.path.join(d, 'LIG_tleap.in')) as f:
                text = f.read()
            self.assertIn('solvatebox LIG TIP3PBOX 15', text)

    def test_tleapChecker_removes_duplicates(self):
        with TempDir() as d:
            path = os.path.join(d, 'LIG_tleap.in')
            with open(path, 'w') as f:
                f.write('source leaprc.gaff\n')
                f.write('source leaprc.gaff\n')
                f.write('quit\n')
            iface = amberInterface(d)
            iface.tleapChecker(d)
            with open(path) as f:
                lines = f.readlines()
            self.assertEqual(lines.count('source leaprc.gaff\n'), 1)

    def test_readMetalBonds_and_connections(self):
        with TempDir() as d:
            with open(os.path.join(d, 'metalConnections'), 'w') as f:
                f.write('0 1 N\n0 5 N\n')
            with open(os.path.join(d, 'Connections'), 'w') as f:
                f.write('0 1 2 3\n4 5 6\n')
            iface = amberInterface(d)
            self.assertEqual(iface.readMetalBonds(d),
                             ['0-N 1', '0-N 5'])
            self.assertEqual(iface.readConnections(d),
                             ['0', '1', '2', '3', '4', '5', '6'])

    def test_equil_writes_21_files(self):
        with TempDir() as d:
            os.makedirs(os.path.join(d, 'equilibration'))
            iface = amberInterface(d)
            iface.equil(d)
            files = sorted(os.listdir(os.path.join(d, 'equilibration')))
            self.assertEqual(len(files), 21)


if __name__ == '__main__':
    unittest.main()
