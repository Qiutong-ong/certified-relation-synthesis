"""Recover unknown coefficients by joining projected response-weighted factors."""

from itertools import combinations_with_replacement
import numpy as np
from .growth import monomial


def search(s):
    from .synth import value

    if s.d > 9 or s.n < 24:
        return
    E = set()
    for k in range(1, 6):
        for terms in combinations_with_replacement(range(2 * s.d), k):
            if s.d > 6 and k > 3:
                break
            q = np.bincount(terms, minlength=2 * s.d)
            e = q[: s.d] - q[s.d :]
            if abs(e).sum() == k and abs(e).max() <= 3:
                E.add(tuple(e))
    nodes = [monomial(e) for e in sorted(E)]
    nodes += [
        (op, i) for i in range(s.d) for op in ("sin", "cos", "sqrt", "exp", "log")
    ]
    idx = np.linspace(0, s.n - 1, 24, dtype=int)
    T = np.array([value(n, s.X[idx]) for n in nodes])
    ok = np.flatnonzero(np.isfinite(T).all(1) & (np.max(abs(T), axis=1) < 1e12))
    T = T[ok]
    direction = np.sin(np.arange(len(idx)) * 2.34)
    for power in (1.0, 2.0, 0.5):
        y = s.y[idx] ** power
        if not np.isfinite(y).all() or np.linalg.norm(y) < 1e-14:
            continue
        u = y / np.linalg.norm(y)

        def strip(A):
            R = A - (A @ u)[:, None] * u
            z = np.linalg.norm(R, axis=1)
            return R / np.maximum(z[:, None], 1e-30)

        A = strip(T)
        B = strip(T * y)
        ka = abs(A @ direction)
        kb = abs(B @ direction)
        order = kb.argsort()
        lo = np.searchsorted(kb[order], ka - 1e-7)
        hi = np.searchsorted(kb[order], ka + 1e-7)
        for i in np.flatnonzero(hi > lo):
            js = order[lo[i] : min(hi[i], lo[i] + 20)]
            for j in js[abs(B[js] @ A[i]) > 1 - 1e-11]:
                a, b = nodes[ok[i]], nodes[ok[j]]
                # y^p = c*a + k*b*y^p. Solve on the full train partition.
                z = s.y**power
                M = np.column_stack([value(a, s.X[: s.n]), z * value(b, s.X[: s.n])])
                if not np.isfinite(M).all():
                    continue
                w = np.linalg.lstsq(M, z, rcond=1e-12)[0]
                if np.linalg.norm(M @ w - z) > 1e-6 * np.linalg.norm(z):
                    continue
                if abs(w[0]) < 1e-13:
                    continue
                node = ("/", ("*", float(w[0]), a), ("-", 1.0, ("*", float(w[1]), b)))
                if power != 1:
                    node = ("^", node, 1.0 / power)
                s.pick([node], value(node, s.X)[None])
                if s.best[1].validation < 1e-9:
                    return
