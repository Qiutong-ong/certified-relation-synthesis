"""Search for hidden counterparts with a common affine scale.
Reconstruct only expressions passing the probe gate."""

import numpy as np


def complement(s):
    from .synth import OPS, value

    d = s.d
    if d < 2 or d > 7:
        return
    # Extend one side first. Keep both directional signs and the orientation
    # of every division because they may enter a nonlinear operator.
    idx = np.linspace(0, s.n - 1, 14, dtype=int)
    X = s.X[idx]
    y = s.y[idx]
    if y.std() < 1e-13:
        return
    roots = list(range(d))
    short = roots + [
        (op, i, j)
        for op in ("+", "-", "*", "/")
        for i in roots
        for j in roots
        if i != j and (i < j or op in ("-", "/"))
    ]
    B = np.array([value(t, X) for t in short])

    def centered(a):
        a = a - a.mean(1, keepdims=True)
        a /= np.maximum(1e-15, np.linalg.norm(a, axis=1, keepdims=True))
        a[~np.isfinite(a).all(1)] = 0
        return a

    variants = [None, "sin", "cos", "sqrt", "log1p", "log", "exp", "sq"]

    def bank(h):
        return np.vstack(
            [
                h if op is None else h * h if op == "sq" else OPS[op](h)
                for op in variants
            ]
        )

    def wrap(n, j):
        op = variants[j]
        return n if op is None else ("^", n, 2.0) if op == "sq" else (op, n)

    def scan(P, Q, nodes, side):
        # Recover a hidden right operand through the inverse root map.
        # A final free scale is eliminated by directional matching.
        R = bank(P)
        for op, U in [
            ("*", y / Q),
            ("/", y * Q),
            ("+", y - Q),
            ("-", y + Q),
            ("rev", Q / y),
        ]:
            if op in ("+", "-"):
                U = centered(U.copy())
                L = centered(R.copy())
            else:
                U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-15)
                L = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-15)
            dot = L @ U.T
            ii, jj = np.where(abs(dot) > 1 - 1e-11)
            for i, j in list(zip(ii, jj))[:8]:
                a = wrap(nodes[i % len(nodes)], i // len(nodes))
                b = wrap(side[j % len(side)], j // len(side))
                t = ("/", b, a) if op == "rev" else (op, a, b)
                s.pick([t], value(t, s.X)[None, :])
                if s.best[1].validation < 1e-9:
                    return True
        return False

    if scan(B, bank(B), short, short):
        return
    triple = [
        (op, a, j) for op in ("*", "/", "+", "-") for a in short[d:] for j in roots
    ]
    triple.extend(("/", j, a) for j in roots for a in short[d:])
    P = np.array([value(t, X) for t in triple])
    scan(P, B, triple, short)
