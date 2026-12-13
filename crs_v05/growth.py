"""Remove amplitude and all external powers before testing an inner law."""

import numpy as np
from itertools import product


def monomial(e):
    z = 1.0
    for j, a in enumerate(e):
        if not a:
            continue
        n = j if a == 1 else ("^", j, float(a))
        z = n if type(z) is float and z == 1.0 else ("*", z, n)
    return z


def search(s):
    if not (2 <= s.d <= 6 and (s.X > 0).all() and (s.y != 0).all() and s.n >= 24):
        return
    from .synth import value

    x = np.log(s.X[: s.n])
    basis = np.c_[np.ones(s.n), x]
    inv = np.linalg.pinv(basis)
    t = np.log(abs(s.y))
    E = np.array(
        [e for e in product(range(-2, 3), repeat=s.d) if 0 < sum(map(abs, e)) <= 5]
    )
    Z = np.exp(E @ x.T)

    def wrap(op, a):
        if op == "sqsin":
            return ("^", ("sin", a), 2.0)
        if op == "sqcos":
            return ("^", ("cos", a), 2.0)
        if op in ("thermal", "sigmoid"):
            return ("/", 1.0, ("+", ("exp", a), -1.0 if op == "thermal" else 1.0))
        if op == "root":
            return ("sqrt", ("+", 1.0, a))
        return (op, a)

    def check(F, op, c):
        ratio = t - np.log(abs(F))
        coef = ratio @ inv.T
        delta = ratio - coef @ basis.T
        loss = np.sum(delta**2, axis=1)
        loss[~np.isfinite(loss)] = np.inf
        for i in np.argsort(loss)[:2]:
            if loss[i] > 1.0e-5 * s.n:
                break
            a = monomial(E[i])
            if c != 1:
                a = ("*", float(c), a)
            b = monomial(np.round(coef[i, 1:] * 2) / 2)
            node = wrap(op, a)
            if type(b) is not float or b != 1.0:
                node = ("*", b, node)
            s.pick([node], value(node, s.X)[None, :])
            if s.best[1].validation < 1.0e-9:
                return True

    for c in [
        1.0,
        2.0,
        0.5,
        np.pi,
        2 * np.pi,
        1 / (2 * np.pi),
        np.pi / 2,
        4 * np.pi,
        1 / (4 * np.pi),
        -1.0,
        -2.0,
    ]:
        a = c * Z
        for op, F in [
            ("sin", np.sin(a)),
            ("cos", np.cos(a)),
            ("exp", np.exp(a)),
            ("sqsin", np.sin(a) ** 2),
            ("sqcos", np.cos(a) ** 2),
            ("thermal", 1 / np.expm1(a)),
            ("sigmoid", 1 / (1 + np.exp(a))),
            ("root", np.sqrt(1 + a)),
        ]:
            if check(F, op, c):
                return
    # Two external products, with unknown weights, tested after removing the mean.
    A = Z - Z.mean(axis=1, keepdims=True)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    y = s.y - s.y.mean()
    y = y / np.linalg.norm(y)
    g = A @ y
    for start in range(0, len(A), 256):
        h = g[start : start + 256, None]
        B = A[start : start + 256] @ A.T
        r = (g - B * h) ** 2 / np.maximum(1 - B**2, 1e-12) + h * h
        i, j = np.unravel_index(np.argmax(r), r.shape)
        if r[i, j] > 0.999:
            ns = [monomial(E[k]) for k in (start + i, j)]
            s.pick(ns, np.stack([value(n, s.X) for n in ns]))
