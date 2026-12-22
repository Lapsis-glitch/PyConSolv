"""Stationary-point harmonic proposals. No temperature interpretation."""

from dataclasses import dataclass
import numpy as np
from .molecule import TARGETS, wrap, embed

RTOL = 1e-9
FACTORS = {
    "kcal/mol/A2": 1.0,
    "kJ/mol/nm2": 1 / 418.4,
    "Eh/bohr2": 627.509474 / 0.529177210903**2,
}


def stencil(gradient, x, h=1e-4, forces=False):
    if not np.isfinite(h) or h <= 0:
        raise ValueError("step")
    H = np.empty((x.size, x.size))
    for k in range(x.size):
        dx = np.zeros_like(x, dtype=float)
        dx.flat[k] = h
        H[:, k] = (gradient(x + dx) - gradient(x - dx)).ravel() / (2 * h)
    return -H if forces else H


def rigid(x, mass):
    w = np.sqrt(np.repeat(mass, 3))
    r = x - np.average(x, axis=0, weights=mass)
    cols = [np.broadcast_to(e, x.shape) for e in np.eye(3)] + [
        np.cross(e, r) for e in np.eye(3)
    ]
    u, s, _ = np.linalg.svd(w[:, None] * np.column_stack([v.ravel() for v in cols]))
    rank = sum(s > s[0] * RTOL)
    return u[:, :rank], u[:, rank:] / w[:, None]


def generalized(K, G):
    g, u = np.linalg.eigh(G)
    keep = g > g.max() * RTOL
    if not keep.any() or g.min() < -RTOL * g.max():
        raise ValueError("metric")
    basis = u[:, keep] / np.sqrt(g[keep])
    lam, v = np.linalg.eigh(basis.T @ K @ basis)
    return lam, basis @ v


@dataclass
class Curvature:
    x: np.ndarray
    atom_map: tuple
    source: str
    H: np.ndarray
    asymmetry: float
    cart: tuple
    torsion: tuple | None
    K: np.ndarray | None
    G: np.ndarray | None
    units: str = "kcal/mol/A2"
    weighted: bool = False
    tolerance: float = RTOL


def curvature(
    s,
    x,
    H=None,
    *,
    atom_map=None,
    geometry=None,
    units="kcal/mol/A2",
    weighted=False,
    source="MMFF94",
    h=1e-4,
):
    s.at(x)
    if weighted or units not in FACTORS:
        raise ValueError("Hessian convention")
    if H is None:
        if units != "kcal/mol/A2" or source != "MMFF94":
            raise ValueError("stencil backend")
        H = stencil(lambda y: s.evaluate(y, True), x, h)
        source += f" h={h}"
    elif atom_map != s.map or not np.array_equal(geometry, x):
        raise ValueError("Hessian reference mismatch")
    H = np.asarray(H, float) * FACTORS[units]
    if H.shape != (x.size, x.size) or not np.isfinite(H).all():
        raise ValueError("Hessian")
    asym = np.linalg.norm(H - H.T) / max(np.linalg.norm(H), 1e-30)
    if asym > 1e-5:
        raise ValueError("asymmetric Hessian")
    H = (H + H.T) / 2
    Q, B = rigid(x, s.mass)
    lam, u = np.linalg.eigh(B.T @ H @ B)
    K = G = torsion = None
    if s.q:
        J = np.column_stack(
            [
                ((s.rotate(x, d) - s.rotate(x, -d)) / 2e-5).ravel()
                for d in np.eye(len(s.q)) * 1e-5
            ]
        )
        w = np.sqrt(np.repeat(s.mass, 3))[:, None]
        J -= Q @ (Q.T @ (w * J)) / w
        G = (w * J).T @ (w * J)
        K = J.T @ H @ J
        torsion = generalized(K, G)
    return Curvature(x.copy(), s.map, source, H, asym, (lam, B @ u), torsion, K, G)


def transform(pair, floor=0.0, soft=False):
    if pair is None:
        raise ValueError("no rotors")
    lam, V = pair
    if lam.min() < -1e-7:
        raise ValueError("unstable reference")
    idx = np.flatnonzero(lam > 1e-7)
    if not idx.size:
        raise ValueError("no positive modes")
    if soft:
        idx = idx[: (len(idx) + 1) // 2]
    return V[:, idx] / np.sqrt(np.maximum(lam[idx], floor))


@dataclass
class Move:
    x: np.ndarray | None
    method: str
    amplitude: float | None = None
    clipped: bool = False
    reason: str = ""
    increments: tuple = ()


def propose(s, x, method, rng, A=None, scale=0.35):
    d = len(s.q)
    if method == "etkdg":
        y = embed(s.mol, rng.integers(1, 2**31 - 1))
        return Move(y, method, reason="embedding" if y is None else "")
    if method == "cart":
        dx = (A @ rng.normal(size=A.shape[1])).reshape(-1, 3)

        def rms():
            return np.sqrt(np.mean(np.sum(dx[s.heavy] ** 2, axis=1)))

        dx *= scale / rms()
        peak = np.linalg.norm(dx, axis=1).max()
        dx /= max(1.0, peak)
        return Move(x + dx, method, float(rms()), bool(peak > 1))
    if not d:
        return Move(None, method, reason="no_rotors")
    if method == "uniform":
        a = rng.uniform(-np.pi, np.pi, d)
    elif method == "staggered":
        a = rng.choice(TARGETS, d) - s.angles(x)
    elif method == "gaussian":
        a = rng.normal(size=d) * np.pi / 3
    elif method in ("full", "soft"):
        a = (
            A
            @ rng.normal(size=A.shape[1])
            * (np.sqrt(d) * np.pi / 3 / np.linalg.norm(A))
        )
    else:
        raise ValueError(method)
    a = wrap(a)
    return Move(
        s.rotate(x, a), method, float(np.sqrt(np.mean(a * a))), increments=tuple(a)
    )
