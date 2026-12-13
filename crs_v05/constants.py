"""Probe-driven internal coefficient search with two-dimensional nuisance spans."""

import numpy as np


def recover(s):
    from .synth import value, OPS

    if not 2 <= s.d <= 6:
        return
    left, right = np.where(~np.eye(s.d, dtype=bool))
    p, q = np.triu_indices(s.d, 1)

    # Each mode defines an observable two-term span after a proposed
    # inner expression is substituted. Solve the two amplitudes analytically.
    def residual(X, y, T):
        a = X[:, p].T
        b = X[:, q].T
        aa = a * a
        bb = b * b
        ab = a * b
        best = []
        for mode in range(3):
            if mode == 0:
                R = y - T
                u = R @ a.T
                v = R @ b.T
                h = aa.sum(1)
                k = bb.sum(1)
                g = ab.sum(1)
                norm = (R * R).sum(1)[:, None]
                den = y @ y
            elif mode == 1:
                h = (T * T) @ aa.T
                k = (T * T) @ bb.T
                g = (T * T) @ ab.T
                u = (T * y) @ a.T
                v = (T * y) @ b.T
                norm = den = y @ y
            else:
                h = aa @ (y * y)
                k = bb @ (y * y)
                g = ab @ (y * y)
                u = (T * y) @ a.T
                v = (T * y) @ b.T
                norm = den = np.maximum(1e-16, (T * T).sum(1)[:, None])
            det = h * k - g * g
            c = (u * k - v * g) / det
            d = (v * h - u * g) / det
            err = (norm - u * c - v * d) / den
            err[~np.isfinite(err) | (det < 1e-14)] = np.inf
            if mode == 2:
                err[np.sum(T * T, axis=1) < 1e-14] = np.inf
            i, j = np.unravel_index(err.argmin(), err.shape)
            best.append(
                (
                    err[i, j],
                    int(i),
                    mode,
                    int(p[j]),
                    int(q[j]),
                    float(c[i, j]),
                    float(d[i, j]),
                )
            )
        return min(best)

    idx = np.linspace(0, s.n - 1, 32, dtype=int)
    X = s.X[idx]
    y = s.y[idx]

    def make(i, j, op, outer, v):
        t = (op, ("*", float(v), int(i)), int(j))
        return ("^", t, 2.0) if outer == "sq" else (outer, t)

    hits = []
    grid = np.linspace(-4, 4, 65)
    for op in ("+", "-", "*", "/"):
        base = OPS[op](
            X[:, left].T[:, None, :] * grid[None, :, None], X[:, right].T[:, None, :]
        )
        for outer in ("sin", "cos", "log1p", "sqrt", "exp", "sq"):
            T = base**2 if outer == "sq" else OPS[outer](base)
            T = T.reshape(-1, len(y))
            T[~np.isfinite(T).all(1) | (np.max(abs(T), axis=1) > 1e12)] = np.nan
            for _ in range(2):
                err, t, *_ = residual(X, y, T)
                if err < 0.02:
                    hits.append(
                        (
                            err,
                            op,
                            outer,
                            int(left[t // len(grid)]),
                            int(right[t // len(grid)]),
                            grid[t % len(grid)],
                        )
                    )
                T[t // len(grid) * len(grid) : (t // len(grid) + 1) * len(grid)] = (
                    np.nan
                )
    for _, op, outer, i, j, g in sorted(hits)[:18]:
        step = 0.125
        for k in range(9):
            vals = g + step * np.linspace(-1, 1, 17)
            nodes = [make(i, j, op, outer, h) for h in vals]
            z = np.array([value(n, s.X[: s.n]) for n in nodes])
            e, t, mode, a, b, c, d = residual(s.X[: s.n], s.y, z)
            if not np.isfinite(e):
                break
            g = vals[t]
            step /= 8
            if k < 8:
                continue
            n = nodes[t]
            if mode == 0:
                ns = [n, a, b]
            elif mode == 1:
                ns = [("*", n, a), ("*", n, b)]
            else:
                ns = [("/", n, ("+", ("*", c, a), ("*", d, b)))]
            s.pick(ns, np.stack([value(t, s.X) for t in ns]))
            if s.best[1].validation < 1e-7:
                return
