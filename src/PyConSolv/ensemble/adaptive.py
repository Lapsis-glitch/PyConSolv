"""Online promotion from within-molecule proxy errors, in kcal/mol."""

import numpy as np
from scipy.spatial.distance import pdist, cdist


def batches(groups, system, limit, evaluate):
    """Spend 4 then 3 slots per round. Failures cost a slot, without fitting a residual."""
    cap = min(limit or len(groups), len(groups))
    if cap == len(groups):
        return evaluate(groups)
    feat = np.array([pdist(np.asarray(g["x"])[system.identity_atoms]) for g in groups])
    feat /= np.sqrt(max(1, feat.shape[1]))
    base = np.array([g["energy"] for g in groups], float)
    base -= base.min()
    picked, results = [], []
    while len(picked) < cap:
        valid = [(i, r["energy"] - base[i]) for i, r in zip(picked, results) if "energy" in r]
        score = base.copy()
        if len(valid) >= 2:
            ids, errors = zip(*valid)
            weights = np.exp(-0.5 * (cdist(feat, feat[list(ids)]) / 0.45) ** 2)
            centered = np.clip(errors - np.median(errors), -3, 3)
            score += weights @ centered / (1 + weights.sum(1))
        batch = []
        size = min(3 if picked else 4, cap - len(picked))
        for _ in range(size):
            rank = score.copy()
            if picked:
                dist = cdist(feat, feat[picked]).min(1)
                rank -= 1.5 * np.minimum(1, dist / 0.6)
                rank[picked] = np.inf
            i = int(rank.argmin())
            picked.append(i)
            batch.append(groups[i])
        rows = evaluate(batch)
        if len(rows) != size:
            raise RuntimeError("Missing refinement results")
        results.extend(rows)
    return results
