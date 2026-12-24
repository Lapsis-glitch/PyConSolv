"""Online promotion from within-molecule proxy errors, in kcal/mol."""

import numpy as np
from scipy.spatial.distance import pdist, cdist


def batches(groups, system, limit, evaluate, recorded=lambda k, choose: choose()):
    """Spend 4 then 3 slots per round. Failures cost a slot, without fitting a residual.

    recorded(k, choose) returns the class IDs of batch k, from an earlier run if there was one.
    """
    cap = min(limit or len(groups), len(groups))
    if cap == len(groups):
        return evaluate(groups)
    feat = np.array([pdist(np.asarray(g["x"])[system.identity_atoms]) for g in groups])
    feat /= np.sqrt(max(1, feat.shape[1]))
    base = np.array([g["energy"] for g in groups], float)
    base -= base.min()
    index = {g["id"]: i for i, g in enumerate(groups)}
    picked, results, rounds = [], [], 0
    while len(picked) < cap:
        valid = [(i, r["energy"] - base[i]) for i, r in zip(picked, results) if "energy" in r]
        score = base.copy()
        if len(valid) >= 2:
            ids, errors = zip(*valid)
            weights = np.exp(-0.5 * (cdist(feat, feat[list(ids)]) / 0.45) ** 2)
            centered = np.clip(errors - np.median(errors), -3, 3)
            score += weights @ centered / (1 + weights.sum(1))
        size = min(3 if picked else 4, cap - len(picked))

        def choose():
            taken = list(picked)
            for _ in range(size):
                rank = score.copy()
                if taken:
                    dist = cdist(feat, feat[taken]).min(1)
                    rank -= 1.5 * np.minimum(1, dist / 0.6)
                    rank[taken] = np.inf
                taken.append(int(rank.argmin()))
            return [groups[i]["id"] for i in taken[len(picked) :]]

        ids = recorded(rounds, choose)
        rounds += 1
        new = [index[i] for i in ids]
        picked.extend(new)
        batch = [groups[i] for i in new]
        rows = evaluate(batch)
        if len(rows) != size:
            raise RuntimeError("Missing refinement results")
        results.extend(rows)
    return results
