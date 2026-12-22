"""Low-overhead driver for the same SciPy 1.15 L-BFGS-B used in M1.5."""
import numpy as np
from scipy.optimize import _lbfgsb
from PyConSolv.sampling.counted import CountedResult


def relax(s, y, limit=1000):
    r = CountedResult(y.copy())
    r.reason = s.check(y)
    if r.reason:
        return r
    mol = s.at(y)
    ff = s.field(mol)
    z = r.x.ravel()
    m, n = 15, z.size
    bounds = np.zeros(n)
    flags = np.zeros(n, np.int32)
    work = np.zeros(2*m*n + 5*n + 11*m*m + 8*m)
    def ints(k):
        return np.zeros(k, np.int32)
    task = ints(2)
    state = (work, ints(3*n), task, ints(4), ints(44), np.zeros(29), 40, ints(2))
    e, g = 0., np.zeros(n)
    while True:
        _lbfgsb.setulb(m, z, bounds, bounds, flags, e, g, 10., 1e-5, *state)
        if task[0] == 3:
            pos = z.tolist()
            e = ff.CalcEnergy(pos)
            r.energies += 1
            if r.initial is None:
                r.initial = e
            g = np.asarray(ff.CalcGrad(pos))
            r.gradients += 1
            if not np.isfinite(e) or not np.isfinite(g).all():
                r.reason = 'nonfinite'
                return r
        elif task[0] == 1:
            r.iterations += 1
            if r.iterations >= limit:
                task[:] = 5, 504
        else:
            break
    r.converged = bool(task[0] == 4)
    final = s.at(r.x)
    f = s.field(final)
    r.energy = f.CalcEnergy()
    r.residual = float(np.max(np.abs(f.CalcGrad())))
    r.gradients += 1
    r.energies += 1
    if not np.isfinite([r.energy, r.residual]).all():
        r.reason = 'nonfinite'
    elif not r.converged:
        r.reason = 'iterations' if r.iterations>=limit else 'optimizer'
    elif r.residual>1e-3:
        r.reason = 'residual'
    else:
        r.reason = s.check(r.x)
    return r
