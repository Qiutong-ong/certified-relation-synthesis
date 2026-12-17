"""Certified partial dots with a coordinate order learned from close decisions."""

from dataclasses import replace

import numpy as np

from .certified_argmax import CertifiedArgmax
from .certified_wide import SealedSnapshot, frozen


def coordinate_order(model, history, *, objective="margin"):
    """Estimate which coordinates contribute to separating near winners."""
    if not isinstance(model, CertifiedArgmax):
        raise TypeError("expected CertifiedArgmax")
    x = np.asarray(history, dtype="f")
    if x.ndim != 2 or len(x) == 0 or x.shape[1] != model.d or not np.isfinite(x).all():
        raise ValueError("invalid history")
    if objective == "energy":
        importance = np.mean(x.astype("d") ** 2, axis=0)
    elif objective == "margin":
        importance = np.zeros(model.d)
        # A close rival is a training heuristic. All query certificates ignore it.
        weights = model.w.astype("d")
        for start in range(0, len(x), 32):
            q = x[start : start + 32].astype("d")
            ranks = q @ weights.T
            if model.n == 1:
                return np.arange(model.d)
            pairs = np.argpartition(ranks, -2, axis=1)[:, -2:]
            a, b = pairs[:, 1], pairs[:, 0]
            swap = ranks[np.arange(len(q)), a] < ranks[np.arange(len(q)), b]
            winner, rival = np.where(swap, b, a), np.where(swap, a, b)
            gaps = (model.w[winner].astype("d") - model.w[rival]) * q
            importance += (
                gaps / np.maximum(np.abs(gaps).sum(1, keepdims=True), 1e-300)
            ).sum(0)
    else:
        raise ValueError("unknown objective")
    return np.argsort(-importance, kind="stable")


class CoordinateArgmax(SealedSnapshot):
    """Use a shared safe prefix and complete surviving rows with the base kernel."""

    def __init__(self, model, order, prefix, *, groups=1):
        if not isinstance(model, CertifiedArgmax):
            raise TypeError("expected CertifiedArgmax")
        order = np.asarray(order)
        if (
            order.dtype.kind not in "iu"
            or order.shape != (model.d,)
            or not np.array_equal(np.sort(order), np.arange(model.d))
            or type(prefix) is not int
            or not 0 < prefix < model.d
            or type(groups) is not int
            or not 1 <= groups <= min(16, model.d - prefix)
        ):
            raise ValueError("expected a permutation and a proper prefix")
        self.model = model
        self.head = frozen(order[:prefix])
        self.tail = tuple(
            frozen(indices) for indices in np.array_split(order[prefix:], groups)
        )
        self.weights = frozen(np.ascontiguousarray(model.w[:, self.head]))
        # Float32 squares are exact in binary64. Inflate all reductions,
        # products and square roots using the existing dimension-based margin.
        self.head_norm = frozen(self._norm(self.weights, axis=1))
        tail_norm = np.empty((groups, model.n))
        for g, indices in enumerate(self.tail):
            for start in range(0, model.n, 1024):
                block = model.w[start : start + 1024, indices]
                tail_norm[g, start : start + len(block)] = self._norm(block, axis=1)
        self.tail_norm = frozen(tail_norm)
        self._seal()

    def _norm(self, values, axis=None):
        return np.sqrt(np.sum(np.square(values, dtype="d"), axis=axis)) * (
            1 + self.model.e
        )

    def predict(self, query):
        model = self.model
        x = model._input(query)
        if not np.any(x):
            return model.predict_full(x)
        q = x[self.head]
        prefix_size = self.head_norm * self._norm(q)
        if prefix_size.max() >= np.finfo("f").max / 4:
            return model.predict_full(x)
        partial = self.weights @ q.astype("f")
        if not np.isfinite(partial).all():
            return model.predict_full(x)
        residual = sum(
            norm * self._norm(x[indices])
            for norm, indices in zip(self.tail_norm, self.tail, strict=True)
        )
        roundoff = model.e32 * prefix_size + 4 * (model.d + 2) * np.finfo("f").tiny
        error = np.nextafter((residual + roundoff) * (1 + model.e), np.inf)
        champion = int(np.argmax(partial))
        score = float(model.w[champion] @ x)
        lower = np.nextafter(
            score - model.e * model.row_norm[champion] * np.max(abs(x)), -np.inf
        )
        upper = np.nextafter(partial.astype("d") + error, np.inf)
        rows = np.flatnonzero(upper >= lower)
        if len(rows) == 0 or len(rows) > 0.4 * model.n:
            return model.predict_full(x)
        winner, exact = model._choose(x, rows)
        receipt = model._full_receipt(x, winner, exact)
        return winner, replace(receipt, evaluated_rows=len(rows))


class LearnedPrefixArgmax(SealedSnapshot):
    """Route compact queries to a shorter certified prefix.

    The routing threshold is fitted to observed certified work, not accuracy
    labels. Both strategies pay their own tail bound on every prediction.
    """

    def __init__(self, model, order, prefixes, validation):
        if not isinstance(model, CertifiedArgmax):
            raise TypeError("expected CertifiedArgmax")
        queries = np.asarray(validation, dtype="f")
        if (
            queries.ndim != 2
            or queries.shape[1] != model.d
            or len(queries) < 16
            or not np.isfinite(queries).all()
        ):
            raise ValueError("expected at least 16 finite validation queries")
        sizes = sorted(set(prefixes))
        if len(sizes) < 2:
            raise ValueError("at least two distinct prefixes required")
        plans = [CoordinateArgmax(model, order, size) for size in sizes]
        self.probe = plans[0].head
        concentration = self._concentration(queries)
        work = np.asarray(
            [
                [
                    size * model.n + model.d * plan.predict(query)[1].evaluated_rows
                    for query in queries
                ]
                for size, plan in zip(sizes, plans, strict=True)
            ],
            dtype=float,
        )
        stable = int(np.argmin(work.mean(axis=1)))
        baseline = work[stable]
        self.short = self.long = plans[stable]
        self.threshold = float("inf")
        best_gain = 0.0
        for threshold in np.quantile(concentration, [0.25, 0.5, 0.75]):
            compact = concentration >= threshold
            if min(compact.sum(), (~compact).sum()) < 4:
                continue
            long = int(np.argmin(work[:, ~compact].mean(axis=1)))
            short = int(np.argmin(work[: long + 1, compact].mean(axis=1)))
            gain = baseline - np.where(compact, work[short], work[long])
            score = gain.mean() - gain.std(ddof=1) / np.sqrt(len(gain))
            if score > best_gain:
                best_gain = score
                self.short, self.long = plans[short], plans[long]
                self.threshold = float(threshold)
        self._seal()

    def _concentration(self, queries):
        squared = np.square(queries, dtype="d")
        return squared[..., self.probe].sum(axis=-1) / np.maximum(
            squared.sum(axis=-1), 1e-300
        )

    def predict(self, query):
        x = self.long.model._input(query)
        plan = self.short if self._concentration(x) >= self.threshold else self.long
        return plan.predict(x)
