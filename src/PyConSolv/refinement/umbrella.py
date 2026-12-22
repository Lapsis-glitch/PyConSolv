"""Periodic harmonic umbrella reweighting, for equilibrated, decorrelated windows only."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.sparse.csgraph import connected_components


def profile(windows, centers, springs, *, bins=24, min_overlap=0.03, min_ess=50):
    """MBAR estimate in kBT. Angles in radians and positive force constants in kBT/rad².

    Windows must share the same unbiased Hamiltonian and temperature. An empty bin has
    undefined free energy. ESS and overlap cannot diagnose hidden slow variables.
    """
    centers = np.asarray(centers, float)
    k = len(windows)
    springs = np.broadcast_to(np.asarray(springs, float), (k,))
    data = [np.asarray(w, float) for w in windows]
    if (
        k < 2
        or centers.shape != (k,)
        or not np.isfinite(centers).all()
        or not np.isfinite(springs).all()
        or np.any(springs <= 0)
        or bins < 2
        or not 0 < min_overlap < 1
        or not np.isfinite(min_ess)
        or min_ess < 1
        or any(x.ndim != 1 or not len(x) or not np.isfinite(x).all() for x in data)
    ):
        raise ValueError("Invalid windows or analysis settings")
    counts = np.array([len(x) for x in data])
    x = (np.concatenate(data) + np.pi) % (2 * np.pi) - np.pi
    dx = (x[None, :] - centers[:, None] + np.pi) % (2 * np.pi) - np.pi
    log_terms = np.log(counts)[:, None] - 0.5 * springs[:, None] * dx**2

    def objective(f):
        joint = log_terms + np.r_[0.0, f][:, None]
        norm = logsumexp(joint, axis=0)
        grad = np.exp(joint - norm).sum(1) - counts
        return (norm.sum() - counts[1:] @ f) / len(x), grad[1:] / len(x)

    fit = minimize(objective, np.zeros(k - 1), jac=True, method="BFGS", options={"gtol": 1e-10})
    if not np.isfinite(fit.x).all() or np.max(abs(fit.jac)) > 1e-7:
        raise ValueError("Unresolved window normalization")
    joint = log_terms + np.r_[0.0, fit.x][:, None]
    norm = logsumexp(joint, axis=0)
    prob = np.exp(joint - norm)
    overlap = (prob @ prob.T) / counts[:, None]
    if connected_components(np.minimum(overlap, overlap.T) >= min_overlap, directed=False)[0] != 1:
        raise ValueError("Disconnected umbrella overlap")
    weights = np.exp(-norm - logsumexp(-norm))
    ess = 1 / (weights @ weights)
    if ess < min_ess:
        raise ValueError("Insufficient effective samples")
    hist, edges = np.histogram(x, bins=bins, range=(-np.pi, np.pi), weights=weights)
    free = np.full(bins, np.nan)
    seen = hist > 0
    free[seen] = -np.log(hist[seen] / hist.max())
    return dict(edges_rad=edges, probability=hist, free_energy_kbt=free, overlap=overlap, ess=ess)
