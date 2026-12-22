"""Per-molecule periodic conditional flow matching over torsion (dihedral) space.

Learns a small deterministic CPU velocity field that transports the uniform
distribution on the d-torus to an optionally weighted archive of conformer
torsion vectors, then integrates it with Heun's method.

Units: every angle in and out is in RADIANS on the d-torus. Inputs may be
unbounded; they are wrapped to [-pi, pi). Outputs lie in [-pi, pi). Velocities
are radians per unit of (dimensionless) flow time t in [0, 1].

"""

from __future__ import annotations

import numpy as np

_TWO_PI = 2.0 * np.pi
_HID = 64  # hidden width
_ITERS = 500  # training iterations (fixed -> deterministic)
_BATCH = 256  # conditional-pair batch size
_LR = 3e-3
_VMAX = 50.0  # velocity clamp, radians per unit flow time


def _wrap(x):
    """Map radians to [-pi, pi); equivalently the shortest signed representative."""
    return (x + np.pi) % _TWO_PI - np.pi


def _validate(angles, n, seed, steps, weights):
    a = np.asarray(angles, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("angles must be shape (m, d) in radians, got ndim=%d" % a.ndim)
    if a.size == 0 or a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError("angles must contain at least one conformer and one torsion")
    if not np.all(np.isfinite(a)):
        raise ValueError("angles contains non-finite values")
    m = a.shape[0]
    if isinstance(n, (bool, np.bool_)) or int(n) != n or int(n) < 1:
        raise ValueError("n must be a positive integer")
    if isinstance(steps, (bool, np.bool_)) or int(steps) != steps or int(steps) < 1:
        raise ValueError("steps must be a positive integer")
    if seed is None or isinstance(seed, (bool, np.bool_)) or int(seed) != seed or int(seed) < 0:
        raise ValueError("seed must be a non-negative integer")
    if weights is None:
        w = np.full(m, 1.0 / m)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != m:
            raise ValueError("weights must have one entry per conformer (%d)" % m)
        if not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError("weights must be finite and non-negative")
        s = w.sum()
        if not (np.isfinite(s) and s > 0.0):
            raise ValueError("weights must sum to a positive value")
        w = w / s
    return _wrap(a), w, int(n), int(steps), int(seed)


def _init(rng, d):
    sz = (2 * d + 1, _HID, _HID, d)
    p = []
    for i in range(3):
        p.append(rng.normal(0.0, np.sqrt(1.0 / sz[i]), (sz[i], sz[i + 1])))
        p.append(np.zeros(sz[i + 1]))
    return p


def _feats(x, t):
    """Periodic embedding: (sin, cos) per torsion plus flow time."""
    tt = np.broadcast_to(np.asarray(t, dtype=np.float64).reshape(-1, 1), (x.shape[0], 1))
    return np.concatenate([np.sin(x), np.cos(x), tt], axis=1)


def _forward(p, f):
    h1 = np.tanh(f @ p[0] + p[1])
    h2 = np.tanh(h1 @ p[2] + p[3])
    return h2 @ p[4] + p[5], h1, h2


def _grads_numpy(p, f, y):
    out, h1, h2 = _forward(p, f)
    r = out - y
    g = (2.0 / r.size) * r
    gW3, gb3 = h2.T @ g, g.sum(0)
    z2 = (g @ p[4].T) * (1.0 - h2 * h2)
    gW2, gb2 = h1.T @ z2, z2.sum(0)
    z1 = (z2 @ p[2].T) * (1.0 - h1 * h1)
    return [f.T @ z1, z1.sum(0), gW2, gb2, gW3, gb3]


def _field(p, x, t):
    v = _forward(p, _feats(x, t))[0]
    return np.clip(v, -_VMAX, _VMAX)


def fit_sample(angles, n, seed, *, steps=32, weights=None):
    """Fit a periodic flow to `angles` (m, d) radians and draw `n` samples.

    Returns a finite (n, d) float64 array of torsion angles in radians,
    wrapped to [-pi, pi). `steps` is the number of Heun integration steps.
    """
    A, w, n, steps, seed = _validate(angles, n, seed, steps, weights)
    m, d = A.shape
    rng = np.random.default_rng(seed)
    p = _init(rng, d)
    mom = [np.zeros_like(a) for a in p]
    sec = [np.zeros_like(a) for a in p]
    for it in range(1, _ITERS + 1):
        x1 = A[rng.choice(m, _BATCH, p=w)]
        x0 = rng.uniform(-np.pi, np.pi, (_BATCH, d))
        t = rng.uniform(0.0, 1.0, (_BATCH, 1))
        delta = _wrap(x1 - x0)  # shortest geodesic displacement
        feats = _feats(_wrap(x0 + t * delta), t)  # point on that geodesic
        g = _grads_numpy(p, feats, delta)
        for j in range(len(p)):
            mom[j] = 0.9 * mom[j] + 0.1 * g[j]
            sec[j] = 0.999 * sec[j] + 0.001 * g[j] * g[j]
            mh = mom[j] / (1.0 - 0.9**it)
            vh = sec[j] / (1.0 - 0.999**it)
            p[j] -= _LR * mh / (np.sqrt(vh) + 1e-8)
    x = rng.uniform(-np.pi, np.pi, (n, d))
    dt = 1.0 / steps
    for k in range(steps):
        t0 = k * dt
        v1 = _field(p, x, t0)
        v2 = _field(p, _wrap(x + dt * v1), min(t0 + dt, 1.0))
        x = _wrap(x + 0.5 * dt * (v1 + v2))
    if not np.all(np.isfinite(x)):
        raise FloatingPointError("flow integration produced non-finite angles")
    return x


def draw_batch(system, archive, policy, seed, size):
    """Fit on unique past minima with equal class weights. Never inspect future outcomes."""
    angles = np.array([system.angles(np.asarray(r["x"])) for r in archive])
    rng = np.random.default_rng(seed)
    if policy in ("marginal", "resample"):
        return marginal_sample(angles, size, seed, direct=policy == "resample")
    if policy == "harmonic":
        from PyConSolv.sampling.modes import curvature, transform

        # Cap local Hessian work at four centers per batch. Match the radial scale
        # of the isotropic mixture. Exclude unstable centers from this diagnostic.
        draws = []
        for i in rng.permutation(len(archive))[:4]:
            modes = curvature(system, np.asarray(archive[i]["x"]))
            if modes.cart[0].min() < -1e-7 or modes.torsion[0].min() <= 1e-7:
                continue
            lam = modes.torsion[0]
            A = transform(modes.torsion, floor=0.1 * lam.max())
            A *= np.pi / 6 * np.sqrt(len(angles[i])) / np.linalg.norm(A)
            draws.append((angles[i], A))
        if not draws:
            raise ValueError("No stable harmonic center in the sampled archive")
        out = []
        for j in rng.integers(len(draws), size=size):
            center, A = draws[j]
            out.append(center + A @ rng.normal(size=A.shape[1]))
        return _wrap(np.array(out))
    if policy == "mixture":
        return _wrap(
            angles[rng.integers(len(angles), size=size)]
            + rng.normal(0, np.pi / 6, (size, angles.shape[1]))
        )
    if policy == "shuffled":
        for col in angles.T:
            rng.shuffle(col)
    return fit_sample(angles, size, seed)


def marginal_sample(angles, n, seed, *, direct=False, steps=24):
    """Factorized flow matching to per-torsion KDEs or direct draws from the same KDEs.

    For each torsion let Y be a smoothed target and D the wrapped displacement
    from a uniform start. D is uniform and independent of Y. At time t, X=Y-(1-t)D.
    Integrate E[D|X] with Heun. Fourier mode k of the density is attenuated by
    sinc(pi*k*(1-t)). Differentiating that integral gives the velocity numerator.
    The 5% uniform component keeps every conditional density positive.
    """
    a, _, n, steps, seed = _validate(angles, n, seed, steps, None)
    rng = np.random.default_rng(seed)
    m, d = a.shape
    x = rng.uniform(-np.pi, np.pi, (n, d))
    sigma = np.pi / 6
    if direct:
        y = a[rng.integers(m, size=(n, d)), np.arange(d)]
        return np.where(
            rng.random((n, d)) < 0.05, x, _wrap(y + sigma * rng.standard_normal((n, d)))
        )
    k = np.arange(1, 13)
    c = 0.95 * np.exp(-0.5 * (sigma * k) ** 2) * np.exp(-1j * a[:, :, None] * k).mean(0)

    def field(x, remaining):
        if not remaining:
            return np.zeros_like(x)
        z = np.pi * k * remaining
        factors = np.sin(z) / z
        derivative = (np.cos(z) - factors) / z
        terms = np.exp(1j * x[:, :, None] * k) * c
        density = 1 + 2 * (terms.real @ factors)
        return (2 * np.pi * (terms.imag @ derivative)) / density

    for j in range(steps, 0, -1):
        v = field(x, j / steps)
        w = field(x + v / steps, (j - 1) / steps)
        x = _wrap(x + (v + w) / (2 * steps))
    return x
