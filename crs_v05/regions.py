"""Bounded local responses and interaction paths for empirical expressions."""

import numpy as np
from itertools import combinations
from .synth import Model, value


def gates(x):
    """Place smooth shoulders between observed levels, not through repeated values."""
    axes = []
    for i, col in enumerate(x.T):
        v = np.unique(col)
        if len(v) < 2:
            continue
        if len(v) <= 10:
            centers = (v[1:] + v[:-1]) / 2
            widths = (v[1:] - v[:-1]) * 0.04
        else:
            centers = np.unique(
                np.quantile(col, [0.07, 0.17, 0.32, 0.5, 0.68, 0.83, 0.93])
            )
            widths = np.full(len(centers), np.std(col) * 0.11)
        group = []
        for c, w in zip(centers, widths):
            t = ("-", i, float(c))
            group.append(("/", t, ("sqrt", ("+", float(w * w), ("^", t, 2.0)))))
        axes.append(group)
    return axes


def fit_regions(s):
    if s.n < 192 or s.d > 16 or s.best[1].validation < 1e-8:
        return
    groups = gates(s.X[: s.n])
    if not groups:
        return
    # Select pairs whose residual association transfers across disjoint train subsets.
    take = np.random.default_rng(501).permutation(s.n)[:2048]
    X = s.X[take]
    y = s.y[take] - s.y[take].mean()
    base = np.stack([value(q, X) for group in groups for q in group], axis=1)
    base -= base.mean(0)
    reg = 0.002 * len(y)
    coef = np.linalg.solve(base.T @ base + reg * np.eye(base.shape[1]), base.T @ y)
    res = y - base @ coef
    pool = []
    singles = [q for group in groups for q in group]
    for a, b in combinations(groups, 2):
        terms = [("*", p, q) for p in a for q in b]
        z = np.stack([value(q, X) for q in terms])
        z -= z.mean(1, keepdims=True)
        slopes = []
        for h in (0, 1):
            part = z[:, h::2]
            slopes.append((part @ res[h::2]) / np.sqrt((part**2).sum(1) + reg))
        strength = slopes[0] * slopes[1]
        for rank, j in enumerate(np.argsort(-strength)):
            # Reserve space for different pairs even when one main effect dominates.
            pool.append((strength[j] / np.sqrt(1 + rank), terms[j]))
    pool.sort(key=lambda p: p[0], reverse=True)
    limit = min(len(pool), 384)
    terms = singles + [p for _, p in pool[:limit]]

    # Accumulate sufficient statistics in blocks for long streams.
    def design(x):
        return np.stack([value(t, x) for t in terms], axis=1)

    means = np.zeros(len(terms))
    gram = np.zeros((len(terms), len(terms)))
    rhs = np.zeros(len(terms))
    for i in range(0, s.n, 4096):
        z = design(s.X[i : min(s.n, i + 4096)])
        means += z.sum(0)
        gram += z.T @ z
        rhs += z.T @ (s.y[i : i + len(z)] - s.y.mean())
    means /= s.n
    gram -= s.n * np.outer(means, means)
    if not np.isfinite(gram).all():
        return
    valid = design(s.X[s.n :]) - means
    for k in sorted({len(singles), min(len(terms), len(singles) + 64), len(terms)}):
        # Penalize interactions more than direct effects.
        penalty = np.ones(k)
        penalty[len(singles) :] = 2.5
        g = gram[:k, :k] / penalty[:, None] / penalty[None, :]
        vals, U = np.linalg.eigh(g)
        target = U.T @ (rhs[:k] / penalty)
        for strength in (0.00001, 0.0002, 0.002, 0.02, 0.2):
            w = (U @ (target / (np.maximum(vals, 0) + s.n * strength))) / penalty
            bias = float(s.y.mean() - means[:k] @ w)
            err = float(
                np.sqrt(np.mean((valid[:, :k] @ w + s.y.mean() - s.v) ** 2)) / s.scale
            )
            if np.isfinite(err) and err < 0.995 * s.best[1].validation:
                s.best = (
                    (round(err, 10), 100 * k, err),
                    Model(terms[:k], w, bias, err),
                )


def repeated(s):
    """Identify repeated settings and fit main effects across balanced repetitions."""
    x = s.X[: s.n]
    levels = [np.unique(a) for a in x.T]
    if not (
        s.n >= 96
        and s.d <= 12
        and s.best[1].validation > 1e-8
        and max(map(len, levels)) <= 16
    ):
        return
    groups = []
    for i, v in enumerate(levels):
        if len(v) < 2:
            continue
        # One split per gap. Group features together so an entire axis enters at once.
        block = []
        for l, h in zip(v[:-1], v[1:]):
            t = ("-", i, float((l + h) / 2))
            block.append(
                ("/", t, ("sqrt", ("+", float(((h - l) * 0.015) ** 2), ("^", t, 2.0))))
            )
        groups.append((i, block))
    if not groups:
        return
    # Repeated settings: prefer axes with few levels that explain most variation.
    from .synth import Search

    trial = Search(x, s.y, s.X[s.n :], s.v, refinement=s.refinement)
    for i, primary in groups:
        cols = [primary]
        if not np.isin(s.X[s.n :, i], levels[i]).all():
            continue
        for j, block in groups:
            if not np.isin(s.X[s.n :, j], levels[j]).all():
                continue
            if i == j:
                continue
            cells = np.unique(x[:, [i, j]], axis=0, return_counts=True)[1]
            if len(cells) == len(levels[i]) * len(levels[j]) and cells.min() >= 3:
                cols.append(block)
        nodes = sum(cols, [])
        if len(cols) < 2:
            continue
        nodes += [("*", p, q) for p in primary for block in cols[1:] for q in block]
        trial.pick(nodes, np.array([value(q, s.X) for q in nodes]))
    if (
        trial.best[1].nodes
        and trial.best[1].validation < 0.6
        and trial.best[1].validation <= 2 * s.best[1].validation
    ):
        s.best = trial.best
