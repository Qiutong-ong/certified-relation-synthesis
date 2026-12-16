"""Finite action-conditioned increments with learned clipping and coordinate closure."""

from itertools import combinations_with_replacement

import numpy as np

from crs_v05 import Model
from crs_v05.synth import value


def library(d):
    nodes = [1.0, *range(d)]
    for j, k in combinations_with_replacement(range(d), 2):
        nodes.extend([("*", j, k), ("*", j, ("*", k, k))])
        if j != k:
            nodes.append(("*", k, ("*", j, j)))
    den = []
    for j in range(d - 1):
        c = ("cos", j)
        s = ("sin", j)
        den.append(("*", c, c))
        nodes += [("*", s, c)]
        for h in [1.0, 2.0, 3.0]:
            for op in ["sin", "cos"]:
                nodes.append((op, ("*", h, j)))
        for k in range(d):
            if k != j:
                for a in [s, c, ("*", s, c)]:
                    nodes.extend([("*", a, k), ("*", a, ("*", k, k))])
    return nodes, den


def design(x, nodes):
    return np.column_stack([np.broadcast_to(value(n, x), (len(x),)) for n in nodes])


def residual_fit(A, b):
    scale = np.maximum(np.linalg.norm(A, axis=0), 1.0e-12)
    z = A / scale
    w = np.linalg.lstsq(z, b, rcond=1.0e-7)[0]
    yield w / scale
    # Refit after dropping terms whose sample contribution is near the noise floor.
    for tol in [0.0001, 0.003, 0.02]:
        mask = abs(w) > tol * np.linalg.norm(b)
        if mask.any():
            q = np.zeros_like(w)
            q[mask] = np.linalg.lstsq(z[:, mask], b, rcond=1.0e-7)[0]
            yield q / scale


class World:
    def __init__(self, x, delta, method="crs"):
        x, delta = np.asarray(x, float), np.asarray(delta, float)
        if (
            x.ndim != 2
            or delta.shape != x[:, :-1].shape
            or len(x) < 100
            or not np.isfinite(x).all()
            or not np.isfinite(delta).all()
        ):
            raise ValueError("expected finite [state, action] and increments")
        state = x[:, :-1]
        end = state + delta
        self.lo, self.hi = np.min(end, 0), np.max(end, 0)
        self.lo[(end == self.lo).sum(0) < 5] = -np.inf
        self.hi[(end == self.hi).sum(0) < 5] = np.inf
        valid = np.all((end > self.lo) & (end < self.hi), axis=1)
        if valid.sum() < 80:
            raise ValueError("insufficient interior observations")
        # Infer displacement identities from observed transitions, shared by all solvers.
        self.links = {}
        for i, b in enumerate(delta.T):
            for j, z in enumerate(end.T):
                if i != j and z @ z > 0:
                    r = (z @ b) / (z @ z)
                    if np.linalg.norm(b - r * z) < 1.0e-5 * np.linalg.norm(b):
                        self.links[i] = (j, r)
        x, b = x[valid], delta[valid]
        self.nodes, D = library(x.shape[1])
        A = design(x, self.nodes)
        self.method = method
        if method == "sindy":
            from pysindy import STLSQ

            self.base = STLSQ(
                threshold=0.001, alpha=1.0e-8, normalize_columns=True
            ).fit(A, b)
        elif method == "mlp":
            from sklearn.neural_network import MLPRegressor
            from sklearn.preprocessing import StandardScaler

            self.sx, self.sy = StandardScaler(), StandardScaler()
            self.base = MLPRegressor(
                hidden_layer_sizes=(64, 64),
                activation="tanh",
                max_iter=500,
                random_state=7,
                early_stopping=True,
                tol=1.0e-6,
            ).fit(self.sx.fit_transform(x), self.sy.fit_transform(b))
        elif method in ("crs", "explicit"):
            self.models = []
            N = int(0.8 * len(x))
            for y in b.T:
                best = np.inf
                for den in [None] + (D if method == "crs" else []):
                    h = 0 if den is None else value(den, x)
                    aug = A if den is None else np.column_stack([A, -h * y])
                    for w in residual_fit(aug[:N], y[:N]):
                        q = w[-1] if den is not None else 0.0
                        if q <= -0.95:
                            continue
                        err = (A @ w[: A.shape[1]]) / (1.0 + h * q) - y
                        score = np.mean(err[N:] ** 2) * (
                            1 + 0.002 * np.count_nonzero(w)
                        )
                        if score < best:
                            best = score
                            inds = np.flatnonzero(w[: A.shape[1]])
                            expr = [self.nodes[int(k)] for k in inds]
                            if q:
                                expr = [
                                    ("/", n, ("+", 1.0, ("*", float(q), den)))
                                    for n in expr
                                ]
                            chosen = Model(expr, w[inds], 0.0, float(score))
                self.models.append(chosen)
        else:
            raise ValueError("unknown method")

    def step(self, x):
        state = x[:, :-1]
        if self.method == "sindy":
            d = self.base.predict(design(x, self.nodes))
        elif self.method == "mlp":
            d = self.sy.inverse_transform(self.base.predict(self.sx.transform(x)))
        else:
            d = np.column_stack([m.predict(x) for m in self.models])
        out = np.clip(state + d, self.lo, self.hi)
        src = out.copy()
        for i, (j, r) in self.links.items():
            out[:, i] = np.clip(state[:, i] + r * src[:, j], self.lo[i], self.hi[i])
        return out
