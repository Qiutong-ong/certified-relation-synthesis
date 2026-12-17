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


def feature_matrix(nodes, x):
    """Evaluate shared expression subtrees once, in one bounded local batch.

    Constants are scalar, feature roots are views, intermediate vectors are
    retained only while this batch is being constructed. No test labels enter.
    """
    from .synth import OPS
    # Only cache small trees: deep, rarely shared interaction roots would
    # otherwise duplicate the entire design matrix.
    nodes = tuple(nodes)  # Hold every subtree alive for identity-based reuse.
    memo = {}

    def visit(t):
        if isinstance(t, int):
            return x[:, t]
        if isinstance(t, float):
            return t
        key = id(t)  # Reuse actual shared nodes; no numeric-literal aliasing.
        if key in memo:
            return memo[key]
        z = OPS[t[0]](*(visit(a) for a in t[1:]))
        if len(memo) < 512:
            memo[key] = z
        return z

    return np.stack([z if np.ndim(z) else np.full(len(x), z)
                     for z in (visit(t) for t in nodes)])


class _NestedFit:
    """Incremental orthogonal residual learner for nested linear expressions.

    The new direction is a feature with its already learned component removed.
    Its training slope, cross-fold reliability and validation prediction are
    updated together. Well-conditioned competitive fits reuse the existing factor; other fits replay Search.pick.
    """
    def __init__(self, s, regularize=False):
        self.s = s
        self.regularize = regularize
        self.nodes, self.vals, self.q, self.qv, self.slopes = [], [], [], [], []
        self.R = np.zeros((64, 64))
        self.mean = []
        self.pred = np.full(len(s.v), s.y.mean())
        self.target = s.y - s.y.mean()
        self.disabled = False
        self.shrink = []

    def _accept_factor(self, err):
        """Use the factor already produced by learning, not a new full SVD.

        QR is a sufficient representation for least squares in exact arithmetic.
        This fast path is restricted to well-conditioned factors and decisions
        well separated from the incumbent. It is a numerical guard, not a
        formal floating-point equivalence proof. Ambiguous cases replay pick.
        """
        s=self.s; n=len(self.nodes)
        margin=1e-7*(1+s.best[1].validation)
        if not np.isfinite(err) or err>=s.best[1].validation-margin:
            return False
        R=self.R[:n,:n]
        try:
            w,_,rank,sv=np.linalg.lstsq(R,np.asarray(self.slopes),rcond=1e-11)
        except np.linalg.LinAlgError:
            return False
        if rank!=n or not len(sv) or sv[-1]<=sv[0]*1e-6 or not np.isfinite(w).all():
            return False
        bias=float(s.y.mean()-w@self.mean)
        if abs(bias)<1e-12*s.scale: bias=0.
        val=np.stack([z[s.n:] for z in self.vals])
        residual=(w@val+bias-s.v)/s.scale
        actual=float(np.sqrt(residual@residual/len(residual)))
        if not np.isfinite(actual) or abs(actual-err)>1e-9*(1+err) or actual>=s.best[1].validation-margin:
            return False
        from .synth import Model,cost
        size=sum(map(cost,self.nodes))+2*n
        s.best=((round(actual,10),size,actual),Model(list(self.nodes),w,bias,actual))
        return True

    def append(self, node, z):
        s = self.s
        self.nodes.append(node)
        self.vals.append(z)
        j = len(self.nodes) - 1
        if self.disabled or s.guarded:
            s.pick(self.nodes, np.stack(self.vals))
            return
        m = z[:s.n].mean()
        a = z[:s.n] - m
        v = z[s.n:] - m
        self.mean.append(m)
        if j:
            Q = np.asarray(self.q)
            V = np.asarray(self.qv)
            h = Q @ a
            a = a - h @ Q
            # Reorthogonalize; apply exactly the same linear transformation
            # to validation values, without consulting validation labels.
            h2 = Q @ a
            a -= h2 @ Q
            h += h2
            v = v - h @ V
            self.R[:j, j] = h
        r = np.linalg.norm(a)
        if not np.isfinite(r) or r <= 1e-7 * max(np.linalg.norm(z[:s.n] - m), 1e-15):
            self.disabled = True
            s.pick(self.nodes, np.stack(self.vals))
            return
        self.R[j, j] = r
        a, v = a / r, v / r
        self.q.append(a)
        self.qv.append(v)
        w = float(a @ self.target)
        self.slopes.append(w)
        self.pred += w * v
        err = np.linalg.norm(self.pred - s.v) / (s.scale * np.sqrt(len(s.v)))
        # Reuse the small factor for well-separated, well-conditioned winners.
        # Replay ambiguous or ill-conditioned cases through the original solver.
        unstable=not np.isfinite(err) or np.linalg.norm(v)>1e3*np.sqrt(len(s.v)/s.n)
        if unstable or err<=s.best[1].validation+1e-7*(1+s.best[1].validation):
            if unstable or not self._accept_factor(err):
                s.pick(self.nodes,np.stack(self.vals))
        if not self.regularize:
            return
        # The unlearned residual before this direction is admitted. Estimate
        # slopes on disjoint row groups and penalize disagreement. This is a
        # learning heuristic, not an independent statistical certificate.
        residual = self.target.copy()
        if j:
            residual -= np.asarray(self.slopes[:-1]) @ np.asarray(self.q[:-1])
        energy = np.array([a[g::3] @ a[g::3] for g in range(3)])
        fold = np.array([a[g::3] @ residual[g::3] for g in range(3)]) / np.maximum(energy, 1e-15)
        variance = float(np.sum(energy * (fold - w) ** 2))
        reliability = w*w / max(w*w + variance, 1e-30)
        self.shrink.append(reliability)
        # Transfer reliability is encoded in the same orthogonal coordinates,
        # so regularized nested candidates require no additional refit/search.
        slopes = np.asarray(self.slopes)
        for power in (0.5, 1.0):
            coef = slopes * np.power(self.shrink, power)
            err = float(np.linalg.norm(coef @ np.asarray(self.qv) + s.y.mean() - s.v) / (s.scale * np.sqrt(len(s.v))))
            if not np.isfinite(err) or err >= 0.99 * s.best[1].validation:
                continue
            # Export ordinary expression coefficients, then score actual exported
            # arithmetic before accepting. Validation is empirical, not a proof.
            from .synth import Model, cost
            weights = np.linalg.solve(self.R[:j+1,:j+1], coef)
            bias = float(s.y.mean() - weights @ self.mean)
            model = Model(list(self.nodes), weights, bias, err)
            actual = float(np.linalg.norm(model.predict(s.X[s.n:]) - s.v) / (s.scale * np.sqrt(len(s.v))))
            if np.isfinite(actual) and actual < 0.99 * s.best[1].validation:
                model.validation = actual
                size = sum(map(cost, self.nodes)) + 2*len(self.nodes)
                s.best = ((round(actual, 10), size, actual), model)


def path(s, nodes, *, regularize=False):
    n = s.n
    if n < 24 or s.y.std() < 1e-14 or not nodes:
        return
    X = s.X[:n]
    ids = np.random.default_rng(507).permutation(n)[:min(n, 2048)]
    # Pack the three disjoint folds once instead of gathering columns and
    # allocating a squared matrix for every candidate at every iteration.
    a = feature_matrix(nodes, X[ids])
    a -= a.mean(1, keepdims=True)
    norm = np.linalg.norm(a, axis=1)
    active = np.isfinite(norm) & (norm > 1e-10)
    a[~active] = 0
    a[active] /= norm[active, None]
    ys = s.y[ids] - s.y[ids].mean()
    A = [np.ascontiguousarray(a[:, g::3]) for g in range(3)]
    y = [np.ascontiguousarray(ys[g::3]) for g in range(3)]
    del a
    learner = _NestedFit(s, regularize)
    try:
        from scipy.linalg.blas import dger
    except ImportError:
        dger = None
    def refresh():
        return ([b @ r for b, r in zip(A, y)],
                [np.einsum('ij,ij->i', b, b) for b in A])

    def choose(dots, powers):
        dot, size = sum(dots), sum(powers)
        gains = []
        for cross, power in zip(dots, powers):
            w = (dot - cross) / np.maximum(size - power, 1e-12)
            gains.append(2*w*cross - w*w*power)
        merit = sum(gains) + np.minimum(0, np.minimum.reduce(gains))
        merit[~active | (size < 1e-7) | ~np.isfinite(merit)] = -np.inf
        k = int(np.argmax(merit))
        return k, merit

    dots, powers = refresh()
    for i in range(min(n // 4, 64, len(nodes))):
        fresh = i % 8 == 0
        if fresh and i:
            dots, powers = refresh()
        k, merit = choose(dots, powers)
        threshold = 1e-12 * sum(r @ r for r in y)
        # Refresh if the ranking or stopping decision is close. The recurrence
        # is an exact algebraic identity, but these are binary64 computations.
        top = merit[k]
        if len(merit) > 1:
            runner = np.partition(merit, -2)[-2]
        else:
            runner = -np.inf
        uncertainty = 1e-10 * max(1., float(sum(r @ r for r in y)))
        if not fresh and (not np.isfinite(top) or top-threshold <= uncertainty
                          or top-runner <= uncertainty):
            dots, powers = refresh()
            k, merit = choose(dots, powers)
        if merit[k] <= threshold:
            break
        learner.append(nodes[k], value(nodes[k], s.X))
        if s.best[1].validation < 1e-9:
            break
        length = np.sqrt(sum(b[k] @ b[k] for b in A))
        if not np.isfinite(length) or length <= 1e-12:
            active[k] = False
            dots, powers = refresh()
            continue
        direction = [b[k].copy() / length for b in A]
        local = [b @ q for b, q in zip(A, direction)]
        projected = sum(local)
        local_step = [q @ r for q, r in zip(direction, y)]
        step = sum(local_step)
        for g, (b, r, q) in enumerate(zip(A, y, direction)):
            # Fold moments after the rank-one removal, using the same
            # projections needed by the actual learning update:
            # a'=a-pq, y'=y-tq. No independent candidate rescan.
            power = q @ q
            dots[g] += -projected * local_step[g] - step * local[g] + projected * step * power
            powers[g] += -2 * projected * local[g] + projected * projected * power
            powers[g] = np.maximum(powers[g], 0.)
            r -= q * step
            if dger is None:
                b -= projected[:, None] * q
            else:
                out = dger(-1.0, q, projected, a=b.T, overwrite_a=1)
                if not np.shares_memory(out, b):
                    b[:] = out.T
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


def refine(s, *, regularize=False):
    X = s.X[: s.n]
    path(s, list(candidates(X)), regularize=regularize)
    if s.n >= 192 and s.d <= 12 and s.best[1].validation > 1e-8:
        path(s, list(regimes(X)), regularize=regularize)
