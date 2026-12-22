"""MMFF94 in vacuum with explicit objective evaluation accounting."""
from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import fmin_l_bfgs_b

from .molecule import Result, System


@dataclass
class CountedResult(Result):
    energies: int = 0
    gradients: int = 0
    iterations: int = 0


class VacuumDiol(System):
    """Unbranched alpha,omega diols, including the two hydroxyl rotations."""
    def __init__(self, carbons):
        super().__init__(Chem.AddHs(Chem.MolFromSmiles("O" + "C"*carbons + "O")))
        def hydrogen(i):
            h, = [a.GetIdx() for a in self.mol.GetAtomWithIdx(i).GetNeighbors()
                  if a.GetAtomicNum() == 1]
            return h
        self.path = [hydrogen(0), *range(carbons+2), hydrogen(carbons+1)]
        self.q = [tuple(self.path[i:i+4]) for i in range(carbons+1)]

    def field(self, m):
        props = AllChem.MMFFGetMoleculeProperties(m, mmffVariant="MMFF94")
        props.SetMMFFDielectricModel(1)
        props.SetMMFFDielectricConstant(1.)
        return AllChem.MMFFGetMoleculeForceField(m, props, nonBondedThresh=100.)


def minimize(s, x, maxiter=1000):
    """One energy and one gradient per L-BFGS-B call, plus a fresh final audit."""
    r = CountedResult(x.copy())
    r.reason = s.check(x)
    if r.reason:
        return r
    m = s.at(x)
    field = s.field(m)

    def objective(z):
        pos = z.tolist()
        energy = field.CalcEnergy(pos)
        r.energies += 1
        if r.initial is None:
            r.initial = energy
        if not np.isfinite(energy):
            raise FloatingPointError
        grad = np.asarray(field.CalcGrad(pos))
        r.gradients += 1
        if not np.isfinite(grad).all():
            raise FloatingPointError
        return energy, grad

    try:
        z, _, info = fmin_l_bfgs_b(objective, x.ravel(), m=15, factr=10.,
                                  pgtol=1.e-5, maxiter=maxiter, maxls=40)
    except FloatingPointError:
        r.reason = 'nonfinite'
        return r
    assert info['funcalls'] == r.gradients
    r.x = z.reshape(x.shape)
    r.iterations = info['nit']
    r.converged = info['warnflag'] == 0
    exact = s.at(r.x)
    final = s.field(exact)
    r.energy = final.CalcEnergy()
    r.energies += 1
    r.residual = float(np.max(np.abs(final.CalcGrad())))
    r.gradients += 1
    if not np.isfinite([r.energy, r.residual]).all():
        r.reason = 'nonfinite'
    elif not r.converged:
        r.reason = 'iterations' if info['warnflag'] == 1 else 'optimizer'
    elif r.residual > 1.e-3:
        r.reason = 'residual'
    else:
        r.reason = s.check(r.x)
    return r
