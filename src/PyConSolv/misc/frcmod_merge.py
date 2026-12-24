"""Transfer metal force constants from independent MCPB regions to the full system."""
from itertools import combinations
import math
from numbers import Integral
from pathlib import Path
import re

import numpy as np

from .inputparser import METALS
from .stiffness import missing_constants


# MCPB.py names the metals M1 to M9, X1 and so on, and the atoms bound to them Y1 to Y9, Z1 to Z9, A1, B1.
_SITE = re.compile(r'[MXYZAB]\d')


def read_fingerprint(directory):
    """The type of each atom by its zero-based PDB index, the types of the metals, and the bonds to them.

    A metal that is bound to another one gets a name like those of donors. The type that it had before
    is its element in capitals.
    """
    kind, metals, links = {}, set(), []
    for fields in map(str.split, (Path(directory) / 'LIG_standard.fingerprint').read_text().splitlines()):
        if '->' in fields:
            kind[int(fields[1]) - 1] = fields[-1]
            if fields[2] in METALS:
                metals.add(fields[-1])
        elif fields[:1] == ['LINK']:
            links.append(tuple(int(field.split('-')[0]) - 1 for field in fields[1:3]))
    return kind, metals, links


def _site_data(directory):
    """The metal-site types by zero-based ORCA atom index, those of the metals, and the number of atoms."""
    # MCPB uses one-based PDB serials. Connections_old holds the corresponding
    # indices in the optimized geometry, even if ligand components reordered.
    order = [int(i) for i in (directory / 'Connections_old').read_text().split()]
    if sorted(order) != list(range(len(order))):
        raise ValueError(f'Invalid atom order in {directory}/Connections_old')
    kind, metals, _ = read_fingerprint(directory)
    sites = {i: name for i, name in kind.items() if _SITE.match(name)}
    if any(not 0 <= i < len(order) for i in sites):
        raise ValueError(f'Invalid MCPB atom serial in {directory}/LIG_standard.fingerprint')
    if not metals.intersection(sites.values()) or len(set(sites.values())) != len(sites):
        raise ValueError(f'Missing or ambiguous metal-site types in {directory}')
    return {order[i]: name for i, name in sites.items()}, metals, len(order)


def _terms(lines):
    """Yield bonds and angles, allowing spaces around single-letter types."""
    count = 0
    for i, line in enumerate(lines):
        text = line.strip()
        if not text:
            continue
        if text in ('MASS', 'DIHE', 'DIHEDRAL', 'IMPR', 'IMPROPER', 'NONB', 'NONBON'):
            count = 0
        elif text in ('BOND', 'ANGL', 'ANGLE'):
            count = 2 if text == 'BOND' else 3
        elif count:
            match = re.match(r'^\s*([^\s-]+(?:\s*-\s*[^\s-]+){1,2})\s+(.+)$', line)
            if not match:
                raise ValueError(f'Invalid MCPB bond or angle: {line!r}')
            types = tuple(re.split(r'\s*-\s*', match[1]))
            if len(types) != count:
                raise ValueError(f'Invalid MCPB bonded types: {line!r}')
            yield i, types, match[2]


def metal_terms(lines, metals):
    """Yield metal bonds and angles, without the self-angles from duplicate LINK records."""
    for i, types, values in _terms(lines):
        if metals.intersection(types) and (len(types) == 2 or types[0] != types[2] or not _SITE.match(types[0])):
            yield i, types, values


def _constants(types, values):
    """Force constant and equilibrium value of a metal term."""
    numbers = tuple(map(float, values.split()[:2]))
    if (len(numbers) != 2 or not all(map(math.isfinite, numbers)) or numbers[0] < 0 or numbers[1] <= 0
            or (len(types) == 3 and numbers[1] > 180)):
        raise ValueError(f'Invalid fragment parameters for {"-".join(types)}: {values}.')
    return numbers


def check_region_frcmod(directory):
    """Refuse unusable metal terms of a region before the QM calculation of the full system."""
    _, metals, _ = read_fingerprint(directory)
    for _, types, values in metal_terms((Path(directory) / 'LIG_mcpbpy.frcmod').read_text().splitlines(), metals):
        _constants(types, values)
    missing = missing_constants(directory)
    if missing:
        raise ValueError(f'Invalid fragment parameters for {", ".join(missing)}: no force constant. MCPB.py writes '
                         'zero if the Hessian gives a negative constant. Check the geometry of the fragment or '
                         'enlarge it.')


def _straight_constant(hessian, x, i, j, k):
    """Force constant of an angle of 180 degrees, zero if it is negative, as in MCPB.py.

    This is the Seminario method with the mean of the two directions in which the angle can bend.
    """
    from ..interfaces.fftk import HA_BOHR2_TO_KCAL_ANG2, _crossBlock

    sides = []
    for end in (i, k):
        axis, block = x[end] - x[j], _crossBlock(hessian, end, j) * HA_BOHR2_TO_KCAL_ANG2
        sides.append(axis @ axis * np.trace(block) - axis @ block @ axis)
    return 1 / sum(1 / side for side in sides) / 4 if min(sides) > 0 else 0.0


def fill_straight(directory, freq):
    """Compute the constants of angles at metals that are exactly straight.

    Idealized structures have such angles. They have no plane, so MCPB.py divides by zero and writes nan,
    or takes a plane from rounding errors.
    """
    from ..interfaces.fftk import parseOrcaHessian
    from .inputparser import neighbours

    directory, freq = Path(directory), Path(freq)
    file = directory / 'LIG_mcpbpy.frcmod'
    names, metals, links = read_fingerprint(directory)
    lines = file.read_text().splitlines()
    missing = {min(types, types[::-1]): (i, types) for i, types, values in metal_terms(lines, metals)
               if len(types) == 3 and not float(values.split()[1]) < 179.99}  # also true for nan
    if not missing:
        return
    rows = [line.split() for line in (freq / 'input.xyz').read_text().splitlines()[2:] if line.strip()]
    x = np.array([row[1:4] for row in rows], dtype=float)
    near, order = neighbours([row[0] for row in rows], x), [
        int(i) for i in (directory / 'Connections_old').read_text().split()]
    kind = {order[i]: name for i, name in names.items()}
    for i, j in links:
        near[order[i]].add(order[j])
        near[order[j]].add(order[i])
    hessian, found = parseOrcaHessian(freq / 'orca_freq.hess'), {}
    for j, around in enumerate(near):
        for i, k in combinations(sorted(around), 2):
            types = kind[i], kind[j], kind[k]
            key = min(types, types[::-1])
            if key in missing:
                found.setdefault(key, []).append(_straight_constant(hessian, x, i, j, k))
    for key, constants in found.items():
        n, types = missing[key]
        lines[n] = '-'.join(f'{t:<2}' for t in types) + (
            f'   {np.mean(constants):.2f}    180.00    Straight angle, Seminario method in PyConSolv')
    file.write_text('\n'.join(lines) + '\n')


def _elements(directory, size):
    """Check chemical identity when the job contains the original QM geometry."""
    xyz = directory / 'input.xyz'
    if xyz.is_file():
        lines = xyz.read_text().splitlines()
        elements = [line.split()[0].upper() for line in lines[2:] if line.strip()]
        if len(elements) != size or int(lines[0]) != size:
            raise ValueError(f'Atom count in {xyz} does not match Connections_old')
        return elements
    return None


def merge_regions_frcmod(regions, full_dir: Path):
    """Replace full-system MCPB step 2b metal bonds and angles using local QM.

    Each entry is (region MCPB directory, index map). The map gives the
    zero-based full QM index for each local QM atom, or None for a cap.
    Each region owns its own M1/Y1 namespace. Resolve these labels by atom
    identity *before* combining the parameters. Return one translation dict
    per region in input order. Validate all regions before changing the file.
    """
    full_dir = Path(full_dir)
    full, metals, size = _site_data(full_dir)
    elements = _elements(full_dir, size)
    translations = []
    parameters = {}
    seen_atoms = set()
    covered_sites = set()
    for directory, indices in regions:
        directory = Path(directory)
        fragment, own, count = _site_data(directory)
        local = _elements(directory, count)
        if len(indices) != count:
            raise ValueError(f'Wrong number of mapped atoms in {directory}')
        for i, index in enumerate(indices):
            if index is None:
                if local is not None and local[i] != 'H':
                    raise ValueError(f'Only hydrogen caps can be omitted from {directory}')
                continue
            if (not isinstance(index, Integral) or isinstance(index, bool) or
                    not 0 <= index < size or index in seen_atoms):
                raise ValueError(f'Invalid or overlapping QM atom mapping in {directory}')
            if elements is not None and local is not None and local[i] != elements[index]:
                raise ValueError(f'Inconsistent element mapping in {directory} at atom {i + 1}')
            seen_atoms.add(index)

        translation = {}
        for idx, source in fragment.items():
            target = full.get(indices[idx])
            if not target or (target in metals) != (source in own):
                raise ValueError(f'Cannot map fragment site {source}. Check coordination or enlarge the fragment.')
            translation[source] = target
        covered_sites.update(translation.values())
        translations.append(translation)

        check_region_frcmod(directory)
        lines = (directory / 'LIG_mcpbpy.frcmod').read_text().splitlines()
        for _, types, _ in _terms(lines):
            # A stray local label could otherwise resolve to a different
            # region's global metal or donor with the same spelling.
            if any(_SITE.match(t) and t not in translation for t in types):
                raise ValueError(f'Unmapped MCPB site type in {directory}: {types}')
        for _, types, values in metal_terms(lines, own):
            key = tuple(translation.get(t, t) for t in types)
            key = min(key, key[::-1])
            numbers = _constants(types, values)
            if key in parameters and tuple(map(float, parameters[key].split()[:2])) != numbers:
                raise ValueError(f'Conflicting fragment parameters for {"-".join(key)}')
            parameters[key] = values
    if covered_sites != set(full.values()):
        raise ValueError('Fragment and full metal sites differ. Check coordination or enlarge the fragment.')

    target = full_dir / 'LIG_mcpbpy.frcmod'
    lines = target.read_text().splitlines()
    matched = set()
    used = set()
    for i, types, _ in _terms(lines):
        # Duplicate LINK records in MCPB may produce spurious self-angles.
        if len(types) == 3 and types[0] == types[2] and types[0] in covered_sites:
            lines[i] = None
            continue
        if not metals.intersection(types):
            continue
        key = min(types, types[::-1])
        values = parameters.get(key)
        if not values:
            raise ValueError(f'No fragment parameters for {"-".join(types)}. Enlarge the fragment.')
        used.add(key)
        lines[i] = '-'.join(f'{t:<2}' for t in types) + '   ' + values
        if len(types) == 2:
            matched.update(covered_sites.intersection(types))
    if matched != covered_sites:
        raise ValueError('Missing metal or donor bonds in the full MCPB force field.')
    if parameters.keys() != used:
        raise ValueError(f'Missing metal bonds or angles in full MCPB template: {sorted(parameters.keys() - used)}')
    target.write_text('\n'.join(line for line in lines if line is not None) + '\n')
    return translations


def merge_fragment_frcmod(fragment_dir: Path, full_dir: Path, full_indices: list):
    """Transfer the bonded terms of a single capped fragment."""
    return merge_regions_frcmod([(fragment_dir, full_indices)], full_dir)[0]
