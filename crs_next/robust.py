"""Downweight suspect labels with two independent out-of-fold views."""

import numpy as np
from scipy.spatial import cKDTree

from crs_v05 import solve
from crs_v05.regions import gates

from .world import design


def repair(x, y, seed=507):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (
        x.ndim != 2
        or not x.shape[1]
        or len(x) < 40
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("need at least 40 finite samples")
    z = (x - x.mean(0)) / np.maximum(x.std(0), 1e-12)
    smooth = (
        design(x, [n for group in gates(x) for n in group])
        if np.any(x.std(0) > 0)
        else z
    )
    A = np.column_stack([np.ones(len(x)), z, smooth])
    local = np.empty(len(y))
    global_view = np.empty(len(y))
    spread = np.empty(len(y))
    for held in np.array_split(np.random.default_rng(seed).permutation(len(y)), 5):
        keep = np.ones(len(x), bool)
        keep[held] = False
        a = A[keep]
        t = y[keep]
        center = np.median(t)
        w = np.ones(len(t))
        for _ in range(3):
            aw = a.T * w
            coef = np.linalg.solve(
                aw @ a + 0.25 * np.eye(a.shape[1]), aw @ (t - center)
            )
            r = abs(a @ coef + center - t)
            w = 1 / (1 + (r / max(3 * np.median(r), 1.0e-12)) ** 2)
        global_view[held] = A[held] @ coef + center
        near = t[cKDTree(z[keep]).query(z[held], k=11)[1]]
        local[held] = np.median(near, axis=1)
        spread[held] = np.median(abs(near - local[held, None]), axis=1)
    # A rare but locally consistent label should not be removed for smooth-model error alone.
    disagreement = abs(global_view - local)
    noise = max(np.median(abs(global_view - y)), 1.0e-12)
    radius = 3 * noise + 1.5 * spread + disagreement
    diff = y - (0.65 * global_view + 0.35 * local)
    weight = np.clip((abs(diff) / radius - 1.0) * 1.8, 0.0, 1.0)
    return y - weight * diff, weight


def robust_solve(x, y, v, t):
    y = np.asarray(y, float)
    clean, weights = repair(x, y)
    base = solve(x, y, v, t, mode="stable")
    if not weights.any():
        return base
    alternative = solve(x, clean, v, t, mode="stable")

    def score(m):
        residual = np.sort(abs(m.predict(v) - t))
        return np.mean(residual[: max(1, int(0.95 * len(v)))] ** 2)

    return min([base, alternative], key=score)
