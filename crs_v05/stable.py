"""Select signed, piecewise and interaction features by transported residual gain."""

from itertools import combinations
import numpy as np
from .synth import value


def candidates(x):
    # Only train-side statistics define the dictionary.
    axes = []
    for j, col in enumerate(x.T):
        sd = float(col.std())
        if sd < 1e-12:
            continue
        z = ("/", ("-", j, float(col.mean())), sd)
        axes.append(z)
        yield z
        yield ("^", z, 2.0)
        yield ("sin", z)
        yield ("cos", z)
        if col.min() > 0:
            yield ("log", j)
            yield ("/", 1.0, j)
        for knot in np.unique(np.quantile(col, [0.1, 0.25, 0.5, 0.75, 0.9])):
            yield ("abs", ("-", z, float((knot - col.mean()) / sd)))
            # A continuous short transition between two operating regions.
            d = ("-", z, float((knot - col.mean()) / sd))
            yield ("/", d, ("sqrt", ("+", 0.04, ("^", d, 2.0))))
    for a, b in combinations(axes, 2):
        yield ("*", a, b)
        yield ("abs", ("-", a, b))
        yield ("abs", ("+", a, b))
        yield ("*", a, ("abs", b))
        yield ("*", b, ("abs", a))


def path(s, nodes):
    n = s.n
    if n < 24 or s.y.std() < 1e-14:
        return
    X = s.X[:n]

    if not nodes:
        return
    # Bound the working matrix on large inputs. Refit selected terms on all rows.
    ids = np.random.default_rng(507).permutation(n)[: min(n, 2048)]
    y = s.y[ids].copy()
    y -= y.mean()
    A = np.array([value(q, X[ids]) for q in nodes])
    A -= A.mean(1, keepdims=True)
    norm = np.linalg.norm(A, axis=1)
    active = np.isfinite(norm) & (norm > 1.0e-10)
    A[~active] = 0
    A[active] /= norm[active, None]
    groups = [np.arange(i, len(ids), 3) for i in range(3)]
    chosen = []
    vals = []
    for _ in range(min(n // 4, 64, len(nodes))):
        # Estimate a coefficient outside each group and measure how much
        # squared error it would remove inside. All projections use training rows.
        dot = A @ y
        size = np.sum(A * A, axis=1)
        gains = []
        for g in groups:
            sub = A[:, g]
            cross = sub @ y[g]
            power = np.sum(sub * sub, axis=1)
            w = (dot - cross) / np.maximum(size - power, 1.0e-12)
            gains.append(2 * w * cross - w * w * power)
        # Penalize a contribution concentrated in a single group.
        merit = np.sum(gains, axis=0) + np.minimum(0, np.min(gains, axis=0))
        merit[~active | (size < 1.0e-7)] = -np.inf
        k = int(np.argmax(merit))
        if merit[k] <= 1.0e-12 * (y @ y):
            break
        chosen.append(nodes[k])
        vals.append(value(nodes[k], s.X))
        s.pick(chosen, np.stack(vals))
        if s.best[1].validation < 1.0e-9:
            break
        direction = A[k] / np.sqrt(size[k])
        y -= direction * (direction @ y)
        A -= (A @ direction)[:, None] * direction
        active[k] = False


def regimes(x):
    """Allow a dimension's slope and offset to change locally on another axis."""
    axes = []
    for i, c in enumerate(x.T):
        if c.std() > 1e-12:
            axes.append(("/", ("-", i, float(c.mean())), float(c.std())))
    for axis in axes:
        yield axis
        z = value(axis, x)
        # Paired shoulder functions separate the level and slope of each response.
        for center in np.unique(np.quantile(z, [0.15, 0.35, 0.5, 0.65, 0.85])):
            t = ("-", axis, float(center))
            gate = ("/", t, ("sqrt", ("+", 0.01, ("^", t, 2.0))))
            yield gate
            yield ("abs", t)
            for other in axes:
                if other != axis:
                    yield ("*", gate, other)
                    yield ("*", ("abs", t), other)
    for a, b in combinations(axes, 2):
        yield ("*", a, b)
        # Smooth joint sign and relative separation.
        for op in ("+", "-"):
            t = (op, a, b)
            yield ("/", t, ("sqrt", ("+", 0.04, ("^", t, 2.0))))


def refine(s):
    X = s.X[: s.n]
    path(s, list(candidates(X)))
    if s.n >= 192 and s.d <= 12 and s.best[1].validation > 1e-8:
        path(s, list(regimes(X)))
