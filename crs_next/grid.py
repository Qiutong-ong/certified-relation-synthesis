"""Compress a v0.5 model over known discrete design axes into bounded lookup tiles."""

import math

import numpy as np

from crs_v05.bank import check_node, used
from crs_v05.synth import value


class Grid:
    def __init__(self, model, axes, cap=65536, limit=8388608, merge=True):
        self.axes = [np.array(a, float, copy=True) for a in axes]
        if not self.axes or any(
            a.ndim != 1 or not len(a) or not np.isfinite(a).all() for a in self.axes
        ):
            raise ValueError("invalid axes")
        self.sizes = np.array(list(map(len, self.axes)))

        def size(key):
            return math.prod(int(self.sizes[k]) for k in key)

        groups = {}
        for n, w in zip(model.nodes, model.weights, strict=True):
            n = check_node(n, len(axes))
            groups.setdefault(frozenset(used(n)), []).append((n, w))
        # Merge when the union fits in a small tile, choosing minimum expansion.
        while merge and len(groups) > 1:
            pairs = [
                (size(a | b), i, j, a, b)
                for i, a in enumerate(groups)
                for j, b in enumerate(groups)
                if j < i and size(a | b) <= min(cap, 2048)
            ]
            if not pairs:
                break
            _, _, _, a, b = min(pairs)
            terms = groups.pop(a) + groups.pop(b)
            groups.setdefault(a | b, []).extend(terms)
        if (
            any(size(k) > cap for k in groups)
            or sum(size(k) for k in groups) * 8 > limit
        ):
            raise ValueError("table budget exceeded")
        self.bias = float(model.bias)
        self.tiles = []
        for key, terms in groups.items():
            cols = sorted(key)
            x = np.zeros((size(key), len(axes)))
            idx = np.arange(len(x))
            for j in reversed(cols):
                x[:, j] = self.axes[j][idx % self.sizes[j]]
                idx //= self.sizes[j]
            y = np.zeros(len(x))
            for n, w in terms:
                y += w * value(n, x)
            if not np.isfinite(y).all():
                raise ValueError("undefined grid point")
            self.tiles.append((cols, y))
        if not np.isfinite(self.bias):
            raise ValueError("invalid bias")

    def predict(self, codes):
        codes = np.asarray(codes)
        if (
            codes.ndim != 2
            or codes.shape[1] != len(self.axes)
            or codes.dtype.kind not in "iu"
            or (
                len(codes)
                and (codes.min() < 0 or np.any(codes.max(axis=0) >= self.sizes))
            )
        ):
            raise ValueError("invalid grid code")
        y = np.full(len(codes), self.bias)
        for cols, vals in self.tiles:
            j = np.zeros(len(codes), np.intp)
            for k in cols:
                j *= self.sizes[k]
                j += codes[:, k].astype(np.intp, copy=False)
            y += vals[j]
        if not np.isfinite(y).all():
            raise ArithmeticError("overflow")
        return y
