"""Shared helpers for the PyConSolv test suite."""
from itertools import combinations
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np


TEST_ROOT = os.path.dirname(os.path.abspath(__file__))
TESTFILES = os.path.join(TEST_ROOT, 'Testfiles')
REFERENCE = os.path.join(TEST_ROOT, 'TestReference')


def src_root() -> str:
    return os.path.abspath(os.path.join(TEST_ROOT, '..', 'src'))


def db_dir() -> str:
    return os.path.join(src_root(), 'PyConSolv', 'db')


def radii_files() -> tuple:
    return (os.path.join(db_dir(), 'atom-radius.txt'),
            os.path.join(db_dir(), 'metal-radius.txt'))


class TempDir:
    """Context-manager temporary directory. Also restores cwd on exit, so
    interfaces that chdir into the created directory don't leave the test
    process stranded after cleanup.
    """

    def __init__(self):
        self.path = None
        self._orig_cwd = None

    def __enter__(self):
        try:
            self._orig_cwd = os.getcwd()
        except FileNotFoundError:
            self._orig_cwd = TEST_ROOT
        self.path = tempfile.mkdtemp(prefix='pyconsolv-test-')
        return self.path

    def __exit__(self, exc_type, exc, tb):
        try:
            os.chdir(self._orig_cwd or TEST_ROOT)
        except (FileNotFoundError, OSError):
            os.chdir(TEST_ROOT)
        if self.path and os.path.isdir(self.path):
            shutil.rmtree(self.path, ignore_errors=True)


def write(path: str, text: str) -> str:
    with open(path, 'w') as f:
        f.write(text)
    return path


def write_pdb(folder, atoms):
    """Full_PDB.pdb of an MCPB.py job. Each atom is its residue number, its element, x, y and z."""
    Path(folder, 'Full_PDB.pdb').write_text(''.join(
        f'HETATM{i:5d} {element.upper() + str(i):<4} LIG A{residue:4d}    {x:8.3f}{y:8.3f}{z:8.3f}'
        f'  1.00  0.00          {element:>2}\n' for i, (residue, element, x, y, z) in enumerate(atoms, 1)) + 'END\n')


def write_site(folder, metals, ligands, constants=None, default=50.0, reach=2.6):
    """An MCPB.py job after its second step, with a bond from each metal to all atoms within reach.

    metals are elements with x, y and z, ligands are lists of such atoms. constants gives the force
    constants of bonds and angles by their types, such as 'Y1-M1-Y2'. All others are default. Atoms
    that are not bound to a metal have their element in lower case as type. Returns all terms.
    """
    from PyConSolv.misc.inputparser import neighbours

    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    groups = [[metal] for metal in metals] + ligands
    atoms = [(n, *atom) for n, group in enumerate(groups, 1) for atom in group]
    elements, x = [atom[1] for atom in atoms], np.array([atom[2:] for atom in atoms], dtype=float)
    near, links = neighbours(elements, x), []
    for m in range(len(metals)):
        links += [(m, i) for i in range(m + 1, len(atoms)) if np.linalg.norm(x[m] - x[i]) < reach]
    donors = sorted({i for _, i in links})
    kind = {i: element.lower() for i, element in enumerate(elements)}
    kind.update({m: f'M{m + 1}' for m in range(len(metals))})
    kind.update({i: 'YZAB'[n // 9] + str(n % 9 + 1) for n, i in enumerate(donors)})  # also metals bound to others
    for i, j in links:
        near[i].add(j)
        near[j].add(i)
    site = {kind[m] for m in range(len(metals))}
    pairs = [(kind[i], kind[j]) for i, j in links]
    angles = [(kind[i], kind[j], kind[k]) for j, around in enumerate(near) for i, k in combinations(sorted(around), 2)]
    terms = {}
    for types in (*pairs, *angles):
        if site & {*types} and '-'.join(types[::-1]) not in terms:
            terms['-'.join(types)] = (constants or {}).get('-'.join(types), (constants or {}).get(
                '-'.join(types[::-1]), default))
    write_pdb(folder, atoms)
    (folder / 'input.xyz').write_text(f'{len(atoms)}\n\n' + ''.join('%s %f %f %f\n' % atom[1:] for atom in atoms))
    (folder / 'Connections_old').write_text(' '.join(map(str, range(len(atoms)))))
    before = [element.upper() if i < len(metals) else element.lower() for i, element in enumerate(elements)]
    (folder / 'LIG_standard.fingerprint').write_text(''.join(
        f'{atoms[i][0]}-L-{elements[i].upper()}{i + 1} {i + 1} {before[i]} -> {kind[i]}\n' for i in range(len(atoms)))
        + ''.join(f'LINK {i + 1}-A {j + 1}-B\n' for i, j in links))
    rows = {n: ''.join(f'{types}   {k:.2f}   {1.5 if n == 2 else 110.0}\n' for types, k in terms.items()
                       if types.count('-') == n - 1) for n in (2, 3)}
    (folder / 'LIG_mcpbpy.frcmod').write_text(f'BOND\n{rows[2]}\nANGL\n{rows[3]}\nDIHE\n')
    return terms


SAMPLE_XYZ = """3
test water
O  0.000  0.000  0.000
H  0.957  0.000  0.000
H -0.240  0.927  0.000
"""


SAMPLE_METAL_XYZ = """5
Fe tetrahedral dummy
Fe  0.000  0.000  0.000
N   2.000  0.000  0.000
N  -2.000  0.000  0.000
N   0.000  2.000  0.000
N   0.000 -2.000  0.000
"""
