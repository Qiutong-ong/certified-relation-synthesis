"""Empirical-only versioned relation library. Uses no eval or pickle."""

import json
import numpy as np
from .synth import solve, Model, OPS, value
from pathlib import Path


def check_node(n, width, depth=0):
    if depth > 32:
        raise ValueError("depth")
    if type(n) is int and 0 <= n < width:
        return n
    if type(n) is float and np.isfinite(n):
        return n
    if (
        isinstance(n, (list, tuple))
        and n
        and isinstance(n[0], str)
        and n[0] in OPS
        and len(n) == (3 if n[0] in "+-*/^" else 2)
    ):
        return tuple([n[0]] + [check_node(x, width, depth + 1) for x in n[1:]])
    raise ValueError("invalid formula")


def used(n):
    if type(n) is int:
        return {n}
    if isinstance(n, tuple):
        return set().union(*(used(child) for child in n[1:]))
    return set()


class Bank:
    def __init__(self):
        self.rules = {}

    def learn(
        self, name, columns, X, y, training, validation, tolerance=1e-4, *, mode="auto", refinement=False
    ):
        if (
            not isinstance(name, str) or not name
            or any(not isinstance(c, str) or not c for c in columns)
            or name in columns
            or name in self.rules
            or len(set(columns)) != len(columns)
        ):
            raise ValueError("name")
        if any(name in r["dependencies"] for r in self.rules.values()):
            raise ValueError("cannot overwrite a root")
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        if type(training) is not int or type(validation) is not int or min(training, validation) < 1:
            raise ValueError("positive integer split lengths required")
        k = training + validation
        if (
            X.shape != (len(y), len(columns))
            or len(y) - k < 3
            or y.ndim != 1
            or not np.isfinite(y).all()
            or not np.isfinite(X).all()
            or not 0 <= tolerance < np.inf
        ):
            raise ValueError("input")
        m = solve(X[:training], y[:training], X[training:k], y[training:k], mode=mode, refinement=refinement)
        # Export only: remove spurious dependencies if a primitive with a
        # linear calibration reproduces the labels before the holdout.
        if m.validation < 1e-9:
            atoms = list(range(len(columns)))
            simple = atoms + [
                (op, i, j)
                for op in ("+", "-", "*", "/")
                for i in atoms
                for j in atoms
                if i != j
            ]
            for node in simple:
                with np.errstate(all="ignore"):
                    v = value(node, X[:k])
                if not np.isfinite(v).all() or v[:training].std() < 1e-14:
                    continue
                z = v[:training] - v[:training].mean()
                g = float(z @ (y[:training] - y[:training].mean()) / (z @ z))
                b = float(y[:training].mean() - g * v[:training].mean())
                if np.max(abs(g * v + b - y[:k])) < 1e-11 * y[:k].std():
                    m = Model([node], np.array([g]), b, m.validation)
                    break
        pred = m.predict(X[k:])
        scale = np.std(y[k:])
        if scale < 1e-14:
            return {"status": "unidentifiable"}
        e = float(np.sqrt(np.mean((pred - y[k:]) ** 2)) / scale)
        info = dict(
            status="rejected",
            expression=m.expression,
            columns=list(columns),
            holdout=e if np.isfinite(e) else None,
        )
        if np.isfinite(e) and e <= tolerance and m.nodes:
            idx = set().union(*(used(t) for t in m.nodes))
            info.update(
                status="empirical",
                dependencies=[columns[i] for i in sorted(idx)],
                nodes=m.nodes,
                weights=m.weights.tolist(),
                bias=m.bias,
            )
            self.rules[name] = info
        return info

    def predict(self, name, inputs):
        cache = {}
        active = set()

        def get(k):
            if k in cache:
                return cache[k]
            if k in active:
                raise ValueError("cyclic relation dependency")
            if k not in self.rules:
                a = np.asarray(inputs[k], float)
                if a.ndim != 1 or not np.isfinite(a).all():
                    raise ValueError("invalid input")
                cache[k] = a
                return a
            active.add(k)
            r = self.rules[k]
            cols = r["columns"]
            nodes = [check_node(n, len(cols)) for n in r["nodes"]]
            ids = set().union(*(used(t) for t in nodes))
            if not ids:
                raise ValueError("no inputs")
            X = np.zeros((len(get(cols[min(ids)])), len(cols)))
            for i in sorted(ids):
                z = get(cols[i])
                if len(z) != len(X):
                    raise ValueError("length")
                X[:, i] = z
            a = Model(nodes, np.array(r["weights"]), float(r["bias"]), 0).predict(X)
            if not np.isfinite(a).all():
                raise ArithmeticError("outside fitted domain")
            cache[k] = a
            active.remove(k)
            return a

        return get(name)

    def invalidate(self, key):
        gone = {key}
        # Worklist closure remains correct even if rules were reordered.
        while True:
            added = {k for k, r in self.rules.items() if gone.intersection(r["dependencies"])} - gone
            if not added:
                break
            gone.update(added)
        for k in gone:
            self.rules.pop(k, None)
        return sorted(gone)

    def save(self, path):
        Path(path).write_text(json.dumps(self.rules, allow_nan=False, indent=2))

    @classmethod
    def load(cls, path):
        obj = cls()
        data = json.loads(Path(path).read_text())
        roots = set()
        for k, r in data.items():
            cols = r["columns"]
            nodes = [check_node(n, len(cols)) for n in r["nodes"]]
            ids = set().union(*(used(t) for t in nodes))
            deps = [cols[i] for i in sorted(ids)]
            if (
                k in roots
                or k in deps
                or not deps
                or len(nodes) != len(r["weights"])
                or deps != r["dependencies"]
                or not np.isfinite([r["bias"], *r["weights"]]).all()
            ):
                raise ValueError("invalid dependency")
            roots.update(set(deps) - obj.rules.keys())
            obj.rules[k] = r
        return obj
