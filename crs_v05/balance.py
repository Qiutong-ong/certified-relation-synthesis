"""Factor cancellation search. Uses training values only for indexing."""

import numpy as np
from itertools import combinations, product
from .growth import monomial


def pow_node(z, p):
    return z if p == 1 else ("^", z, float(p))


def atoms(d):
    # Signed products, changes of coordinates, and energy over disjoint axes.
    for k in range(1, min(d, 4) + 1):
        for cols in combinations(range(d), k):
            for signs in product((1, -1), repeat=k):
                a = 1.0
                for i, sign in zip(cols, signs):
                    a = (
                        i
                        if sign == 1 and type(a) is float and a == 1.0
                        else ("*" if sign == 1 else "/", a, i)
                    )
                for op in ("sin", "cos", "log", "exp"):
                    yield (op, a)
                if k <= 3:
                    for c in (1.0, -1.0, 2.0, -2.0, 2 * np.pi, 1 / (2 * np.pi)):
                        f = ("exp", ("*", float(c), a))
                        for sign in (-1.0, 1.0):
                            yield ("+", f, sign)
                        yield ("/", ("-", f, 1.0), ("+", f, 1.0))
                for power in (1, 2):
                    z = pow_node(a, power)
                    for c in (1.0, -1.0):
                        yield ("+", c, z)
                        if c == -1.0:
                            yield ("-", 1.0, z)
                    if k <= 3:
                        for c in (-0.5, 0.5, 2.0, -2.0):
                            yield ("exp", ("*", c, z))
                for c in (1.0, -1.0):
                    yield ("+", c, ("exp", a))
                if k <= 3:
                    for c in (np.pi, 2 * np.pi, 0.5, 2.0):
                        for op in ("sin", "cos"):
                            yield (op, ("*", float(c), a))
    D = []
    for i, j in combinations(range(d), 2):
        for op in ("+", "-"):
            z = (op, i, j)
            yield z
            yield (op, pow_node(i, 2), pow_node(j, 2))
            for f in ("sin", "cos", "log", "exp"):
                yield (f, z)
            if op == "-":
                D.append(({i, j}, pow_node(z, 2)))
            for h in range(d):
                for arg in (("/", z, h), ("*", z, h)):
                    for fn in ("sin", "cos", "exp"):
                        yield (fn, arg)
                    yield ("exp", ("*", -0.5, pow_node(arg, 2)))
                if h in (i, j):
                    continue
                yield (op, i, ("*", j, h))
                yield (op, j, ("*", i, h))
                yield ("+", z, h)
                yield ("-", z, h)
                yield ("+", pow_node(z, 2), pow_node(h, 2))
                for m in range(d):
                    if m in (i, j, h):
                        continue
                    yield (op, ("*", i, h), ("*", j, m))
                    yield (op, i, ("/", ("*", j, h), m))
        for angle in range(d):
            yield (
                "-",
                ("+", pow_node(i, 2), pow_node(j, 2)),
                ("*", ("*", 2.0, ("*", i, j)), ("cos", angle)),
            )
    for k in (2, 3):
        for group in combinations(D, k):
            if len(set.union(*(g[0] for g in group))) != 2 * k:
                continue
            z = group[0][1]
            for _, b in group[1:]:
                z = ("+", z, b)
            yield z


def search(s):
    from .synth import value

    if s.d > 9 or s.n < 24 or np.any(s.X[: s.n] == 0) or np.any(s.y == 0):
        return
    idx = np.linspace(0, s.n - 1, 24, dtype=int)
    X = s.X[idx]
    B = np.c_[np.ones(len(idx)), np.log(abs(X))]
    H = np.linalg.pinv(B)
    t = np.log(abs(s.y[idx]))
    target = t - B @ (H @ t)

    def verify(ns):
        residual = t.copy()
        for n, p in ns:
            residual -= p * np.log(abs(value(n, X)))
        w = H @ residual
        if np.max(abs(B @ w - residual)) > 1e-5:
            return False
        e = np.round(w[1:] * 12) / 12
        if np.max(abs(e - w[1:])) > 1e-5:
            e = w[1:]
        z = monomial(e)
        for n, p in ns:
            a = pow_node(n, abs(p))
            z = (
                a
                if type(z) is float and z == 1.0 and p > 0
                else ("*" if p > 0 else "/", z, a)
            )
        if type(z) is float and z == 1.0:
            return False
        u = value(z, s.X)
        if not np.isfinite(u).all():
            return False
        s.pick([z], u[None])
        return s.best[1].validation < 1e-9

    if verify([]):
        return
    nodes = list(atoms(s.d))
    from .stable import feature_matrix

    A = feature_matrix(nodes, X)
    valid = np.flatnonzero(np.isfinite(A).all(1) & (A != 0).all(1))
    L = np.log(abs(A[valid]))
    R = L - (L @ H.T) @ B.T
    # The nuisance subspace is removed identically from target and atoms.
    # For one unknown power solve its amplitude, then recheck the original tree.
    p = (R @ target) / np.maximum(1e-30, np.sum(R * R, axis=1))
    err = np.max(abs(target - p[:, None] * R), axis=1)
    for i in np.flatnonzero((err < 1e-7) & (abs(p) < 10)):
        a = float(round(p[i] * 12) / 12)
        if abs(a - p[i]) > 1e-7:
            a = float(p[i])
        if verify([(nodes[valid[i]], a)]):
            return
    # If T = p*A + q*B, both factors lie on the same unoriented
    # line after removing T. No grid over p,q is required.
    length = np.linalg.norm(target)
    if length < 1e-10:
        return
    u = target / length
    transverse = R - (R @ u)[:, None] * u
    norm = np.linalg.norm(transverse, axis=1)
    I = np.flatnonzero(norm > 1e-9)
    if not len(I):
        return
    rays = transverse[I] / norm[I, None]
    direction = np.cos(np.arange(len(idx)) * 1.34)
    key = abs(rays @ direction)
    order = key.argsort()
    # Collapse exact duplicates from equivalent rewrites in the library.
    packed = np.c_[
        np.round(key, 9), np.round(abs(R[I] @ u) / norm[I], 9), np.round(norm[I], 9)
    ]
    _, keep = np.unique(packed, axis=0, return_index=True)
    order = keep[key[keep].argsort()]
    ends = np.searchsorted(key[order], key[order] + 1e-7)
    for k in np.flatnonzero(ends > np.arange(len(order)) + 1):
        i = order[k]
        js = order[k + 1 : min(ends[k], k + 49)]
        for j in js[abs(rays[js] @ rays[i]) > 1 - 1e-11]:
            l, r = I[i], I[j]
            M = R[[l, r]].T
            w = np.linalg.lstsq(M, target, rcond=1e-10)[0]
            if np.max(abs(w)) > 12 or np.max(abs(M @ w - target)) > 1e-7:
                continue
            a, b = [
                float(round(x * 12) / 12 if abs(x - round(x * 12) / 12) < 1e-7 else x)
                for x in w
            ]
            if verify([(nodes[valid[l]], a), (nodes[valid[r]], b)]):
                return
