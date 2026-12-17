"""Bounded local responses and interaction paths for empirical expressions."""

import numpy as np
from itertools import combinations
from .synth import Model, value
from .stable import feature_matrix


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


def interaction_moments(raw, residual, reg):
    """All pairwise gate scores from second/fourth moments, no pair tensor.

    For feature r_i*r_j, its global center is (R R^T)_ij/n.
    Fold energy uses the Gram of squared gates; fold residual correlation
    uses a residual-weighted Gram. This is the old objective algebraically,
    with different floating-point reductions.
    """
    center=(raw@raw.T)/raw.shape[1]
    slopes=[]
    for h in (0,1):
        a=raw[:,h::2]; r=residual[h::2]; square=a*a
        pair=a@a.T
        energy=square@square.T-2*center*pair+len(r)*center*center
        dot=(a*r)@a.T-center*r.sum()
        slopes.append(dot/np.sqrt(np.maximum(energy,0.)+reg))
    return slopes[0]*slopes[1]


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
    singles = [q for group in groups for q in group]
    raw = feature_matrix(singles, X)
    base = raw.T.copy()
    base -= base.mean(0)
    reg = 0.002 * len(y)
    coef = np.linalg.solve(base.T @ base + reg * np.eye(base.shape[1]), base.T @ y)
    res = y - base @ coef
    pool = []
    offsets = np.cumsum([0]+[len(g) for g in groups])
    strength = interaction_moments(raw, res, reg)
    for i, j in combinations(range(len(groups)), 2):
        a, b = groups[i], groups[j]
        terms = [("*", p, q) for p in a for q in b]
        score = strength[offsets[i]:offsets[i+1],offsets[j]:offsets[j+1]].ravel()
        # Products with nearly equal merit can be ordered differently by
        # floating point reduction. Replay the small ambiguous pair exactly
        # as before (including default argsort tie behavior).
        order=np.argsort(-score)
        close=np.diff(score[order])
        tol=1e-10*max(1.,float(np.max(np.abs(score))))
        if not np.isfinite(score).all() or np.any(np.abs(close)<=tol):
            z=(raw[offsets[i]:offsets[i+1],None,:]*raw[None,offsets[j]:offsets[j+1],:]).reshape(len(terms),len(X))
            z-=z.mean(1,keepdims=True)
            slopes=[]
            for h in (0,1):
                part=z[:,h::2]
                slopes.append((part@res[h::2])/np.sqrt((part**2).sum(1)+reg))
            score=slopes[0]*slopes[1]; order=np.argsort(-score)
        for rank, k in enumerate(order):
            pool.append((score[k]/np.sqrt(1+rank),terms[k]))
    pool.sort(key=lambda p: p[0], reverse=True)
    limit = min(len(pool), 384)
    terms = singles + [p for _, p in pool[:limit]]
    gate_ids = {id(node): i for i, node in enumerate(singles)}
    left = np.array([gate_ids[id(p[1])] for p in terms[len(singles):]], dtype=np.intp)
    right = np.array([gate_ids[id(p[2])] for p in terms[len(singles):]], dtype=np.intp)

    # Accumulate sufficient statistics in blocks for long streams.
    def design(x):
        z = feature_matrix(singles, x)
        out = np.empty((len(terms), len(x)), dtype=z.dtype)
        out[:len(singles)] = z
        for i in range(0, len(left), 64):
            j = min(i+64, len(left))
            np.multiply(z[left[i:j]], z[right[i:j]], out=out[len(singles)+i:len(singles)+j])
        return out.T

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
    if not (s.n >= 96 and s.d <= 12 and s.best[1].validation > 1e-8):
        return
    levels, codes = [], []
    for col in x.T:
        lev, inv = np.unique(col, return_inverse=True)
        if len(lev) > 16:
            return
        levels.append(lev)
        codes.append(inv)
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
    supported = {i: np.isin(s.X[s.n:, i], levels[i]).all() for i, _ in groups}
    balanced = {}
    for i, j in combinations((i for i, _ in groups), 2):
        if not (supported[i] and supported[j]):
            continue
        cells = np.bincount(codes[i]*len(levels[j])+codes[j], minlength=len(levels[i])*len(levels[j]))
        balanced[i,j] = bool(cells.min() >= 3)
    for i, primary in groups:
        cols = [primary]
        if not supported[i]:
            continue
        for j, block in groups:
            if not supported[j]:
                continue
            if i == j:
                continue
            if balanced.get(tuple(sorted((i,j))), False):
                cols.append(block)
        nodes = sum(cols, [])
        if len(cols) < 2:
            continue
        nodes += [("*", p, q) for p in primary for block in cols[1:] for q in block]
        trial.pick(nodes, feature_matrix(nodes, s.X))
    if (
        trial.best[1].nodes
        and trial.best[1].validation < 0.6
        and trial.best[1].validation <= 2 * s.best[1].validation
    ):
        s.best = trial.best
