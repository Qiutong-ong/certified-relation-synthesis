"""Fit approximate factors using reliable amplitudes and test on the original scale."""

import numpy as np
from .growth import monomial
from .balance import atoms, pow_node
from .synth import value


def refine(s):
    # Work with the upper signal range so that additive errors near zero
    # do not dominate log-space projections.
    if not (48 <= s.n <= 512 and s.d <= 9 and s.best[1].validation > 0.015):
        return
    X = s.X[: s.n]
    if np.any(X <= 0) or np.any(s.y == 0):
        return
    y = s.y
    peak = np.quantile(abs(y), 0.8)
    if not peak > 0:
        return
    weight = np.minimum(abs(y) / peak, 1.0)
    B = np.c_[np.ones(s.n), np.log(X)]
    inv = np.linalg.pinv(B * weight[:, None])
    t = np.log(abs(y)) * weight
    base = inv @ t
    target = t - (B @ base) * weight

    # Recombine training columns to expose poles and runaway exp factors.
    rng = np.random.default_rng(502)
    probe = np.column_stack([rng.choice(c, 512) for c in X.T])
    ceiling = 16 * np.max(abs(y))

    def check(node, coeff):
        e = np.round(coeff[1:] * 2) * 0.5
        if abs(e).max() > 9:
            return
        z = monomial(e)
        if node is not None:
            z = node if type(z) is float else ("*", z, node)
        if type(z) is float:
            return
        v = value(z, s.X)
        if not np.isfinite(v).all():
            return
        a = v[: s.n]
        amp = a @ y / max(a @ a, 1e-30)
        if np.linalg.norm(amp * a - y) < 0.18 * s.scale * np.sqrt(s.n):
            if np.linalg.norm(amp * v[s.n :] - s.v) > 0.18 * s.scale * np.sqrt(
                len(s.v)
            ):
                return
            probe_y = amp * value(z, probe)
            if np.isfinite(probe_y).all() and np.max(abs(probe_y)) <= ceiling:
                s.pick([z], v[None, :])

    check(None, base)
    # Keep only the strongest hypotheses per block, with a short power lattice.
    from itertools import islice

    from .stable import feature_matrix

    stream = iter(atoms(s.d))
    while True:
        nodes = list(islice(stream, 512))
        if not nodes:
            break
        L = np.log(abs(feature_matrix(nodes, X))) * weight
        idx = np.flatnonzero(np.isfinite(L).all(1))
        coeff = L[idx] @ inv.T
        R = L[idx] - (coeff @ B.T) * weight
        cross = R @ target
        norm = np.sum(R * R, axis=1)
        p = np.clip(np.rint(2 * cross / np.maximum(norm, 1e-12)) / 2, -4, 4)
        loss = p * p * norm - 2 * p * cross
        for j in np.argsort(loss)[:10]:
            if p[j] == 0:
                continue
            z = pow_node(nodes[idx[j]], abs(p[j]))
            if p[j] < 0:
                z = ("/", 1.0, z)
            check(z, base - p[j] * coeff[j])
