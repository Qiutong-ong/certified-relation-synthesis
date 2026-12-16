"""Refit coefficients on new recordings while preserving the symbolic support."""

from copy import deepcopy

import numpy as np

from .trajectory import flatten, robust, wrap
from .world import design


def transport(model, episodes):
    """Use independent half fits to price each coefficient change, then validate."""
    episodes = list(episodes)
    if len(episodes) < 6 or model.base is not None:
        raise ValueError("need at least six episodes and an explicit Trajectory")
    split = 2 * (len(episodes) // 3)
    fit, hold = episodes[:split], episodes[split:]
    x, d = flatten(fit, model.angles)
    v, t = flatten(hold, model.angles)
    if x.shape[1] != model.width or v.shape[1] != model.width:
        raise ValueError("wrong recording width")
    nxt = x[:, :-1] + d
    alt = deepcopy(model)
    side = np.repeat(np.arange(split) % 2, [len(u) for s, u in fit])
    for j in range(d.shape[1]):
        if j in model.links:
            k, old, end = model.links[j]
            A = (nxt if end else x)[:, [k]]
            before = np.array([old])
            valid = np.ones(len(x), bool)
        else:
            if j not in model.angles:
                q = nxt[:, j]
                if (q == q.max()).sum() >= 3 and np.ptp(q) > 0:
                    alt.hi[j] = q.max()
                if (q == q.min()).sum() >= 3 and np.ptp(q) > 0:
                    alt.lo[j] = q.min()
            valid = (nxt[:, j] > alt.lo[j]) & (nxt[:, j] < alt.hi[j])
            A = design(x, model.models[j].nodes)
            before = model.models[j].weights
        if any((valid & (side == i)).sum() < A.shape[1] + 3 for i in [0, 1]):
            continue
        left, right = [
            robust(A[valid & (side == i)], d[valid & (side == i), j]) for i in [0, 1]
        ]
        shift = robust(A[valid], d[valid, j]) - before
        trust = shift**2 / (shift**2 + (left - right) ** 2 + 1e-24)
        after = before + trust * shift
        if j in model.links:
            alt.links[j] = (k, float(after[0]), end)
        else:
            alt.models[j].weights[:] = after
    scale = np.maximum(d.std(0), 1e-9)

    def loss(m):
        errors = wrap(m.step(v) - v[:, :-1] - t, model.angles) / scale
        return float(np.mean(np.log1p(errors**2)))

    prior, candidate = loss(model), loss(alt)
    return (alt if candidate < prior else deepcopy(model)), (prior, candidate)
