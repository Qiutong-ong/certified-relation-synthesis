"""Standalone empirical relation synthesizer. Only NumPy is used by the search."""

from dataclasses import dataclass
import numpy as np

OPS = {
    "abs": np.abs,
    "sin": np.sin,
    "cos": np.cos,
    "log": np.log,
    "sqrt": np.sqrt,
    "log1p": np.log1p,
    "exp": np.exp,
    "+": np.add,
    "-": np.subtract,
    "*": np.multiply,
    "/": np.divide,
    "^": np.power,
}


def value(node, X):
    if isinstance(node, int):
        return X[:, node]
    if isinstance(node, float):
        return node
    return OPS[node[0]](*(value(t, X) for t in node[1:]))


def render(node):
    if isinstance(node, int):
        return f"x{node}"
    if isinstance(node, float):
        return f"({node})" if np.signbit(node) else str(node)
    if len(node) == 2:
        return node[0] + "(" + render(node[1]) + ")"
    return "(" + render(node[1]) + node[0] + render(node[2]) + ")"


def cost(node):
    if not isinstance(node, tuple):
        return 1
    return 1 + sum(map(cost, node[1:]))


@dataclass
class Model:
    nodes: list
    weights: np.ndarray
    bias: float
    validation: float

    @property
    def expression(self):
        return " ".join(
            [f"{self.bias:.12g}"]
            + [f"{a:+.12g}*{render(n)}" for n, a in zip(self.nodes, self.weights)]
        )

    def predict(self, X):
        X = np.asarray(X, float)
        with np.errstate(all="ignore"):
            if X.ndim != 2:
                raise ValueError("expected sample x feature matrix")
            y = np.full(len(X), self.bias, dtype=float)
            for a, n in zip(self.weights, self.nodes, strict=True):
                y += a * value(n, X)
        return y


def solve(X, y, V, v, *, mode="auto", refinement=False):
    with np.errstate(all="ignore"):
        if mode not in ("auto", "stable", "symbolic", "symbolic_guarded", "adaptive", "structural", "compact"):
            raise ValueError("invalid search mode")
        if type(refinement) is not bool:
            raise ValueError("refinement must be boolean")
        guarded = mode == "symbolic_guarded"
        s = Search(X, y, V, v, refinement=refinement or guarded, guarded=guarded)
        if mode in ("symbolic", "symbolic_guarded") and s.d > 16:
            raise ValueError("symbolic mode supports up to 16 inputs")
        if mode in ("symbolic", "symbolic_guarded") or (
            mode == "auto" and s.d <= 16 and s.n <= 512
        ):
            m = s.find()
            if guarded:
                return s.guarded_pick()
            if mode == "symbolic" or m.validation < 1.0e-9:
                return m
        if s.n < 24:
            # Small partitions cannot support three-way slope transfer.
            for j in range(s.d):
                s.pick([j], s.X[:, j][None])
            if mode in ("adaptive", "structural", "compact"):
                from .learning import adapt_linear

                adapt_linear(s)
            return s.best[1]
        from .stable import refine

        refine(s, regularize=mode in ("adaptive", "structural", "compact"))
        from .regions import fit_regions, repeated

        fit_regions(s)
        repeated(s)
        if mode in ("adaptive", "structural", "compact"):
            from .learning import adapt_linear

            adapt_linear(s)
        if mode == "structural":
            from .structure import evolve

            evolve(s)
        if mode == "compact":
            from .compact import evolve_compact

            evolve_compact(s)
        if mode == "auto":
            from .tolerant import refine as noisy

            noisy(s)
        return s.best[1]


class Search:
    def __init__(self, X, y, V, v, *, refinement=False, guarded=False):
        X, V = np.asarray(X, float), np.asarray(V, float)
        if (
            X.ndim != 2
            or V.ndim != 2
            or len(X) != len(y)
            or len(V) != len(v)
            or X.shape[1] != V.shape[1]
        ):
            raise ValueError("input shape")
        self.X = np.vstack((X, V)).astype(float)
        self.n = len(y)
        self.d = self.X.shape[1]
        self.y = np.asarray(y, float)
        self.v = np.asarray(v, float)
        if not (
            1 <= self.d <= 32
            and self.n >= 8
            and len(v) >= 3
            and self.y.shape == (self.n,)
            and self.v.shape == (len(v),)
            and np.isfinite(self.X).all()
            and np.isfinite(y).all()
            and np.isfinite(v).all()
        ):
            raise ValueError("invalid data")
        with np.errstate(all="ignore"):
            self.scale = max(float(np.std(y)), 1e-15)
            self.Y = (self.y - np.mean(self.y)) / self.scale
        if not np.isfinite(self.scale) or not np.isfinite(self.Y).all():
            raise ValueError("training target exceeds supported floating-point scale")
        self.nodes = []
        self.val = []
        self.seen = set()
        if type(refinement) is not bool:
            raise ValueError("refinement must be boolean")
        self.refinement = refinement
        from .refinement import RefinementIndex

        self.index = RefinementIndex() if refinement else None
        self.best = None
        self.guarded = guarded
        self.shortlist = {}
        self._grouped_fit = None
        self._grouped_checked = False
        self.shallow_aliases = None
        self.pick([], np.empty((0, len(self.X))))
        if self.best is None:
            raise ValueError("initial validation error exceeds supported floating-point scale")

    def add(self, n):
        z = value(n, self.X)
        if not np.isfinite(z).all() or np.max(abs(z)) > 1e15:
            return
        x = z[: self.n]
        s = x.std()
        if s <= 1e-12:
            return
        mean = x.mean()
        a = (x[:12] - mean) / s
        key = (
            np.rint(a * np.sign(a[np.argmax(abs(a))]) * 1e8).astype(np.int64).tobytes()
        )
        admit = (
            self.index.admit(key, z, self.n, self.val, mean=mean, scale=s)
            if self.index is not None
            else key not in self.seen
        )
        if admit:
            self.nodes.append(n)
            self.val.append(z)
            self.seen.add(key)
        elif self.shallow_aliases is not None and len(self.shallow_aliases) < 128:
            representative = self.index.last_match
            if representative is not None and not np.array_equal(
                z, self.val[representative]
            ):
                self.shallow_aliases.append(n)

    def pick(self, nodes, z):
        if not np.isfinite(z).all():
            return
        a = z[:, : self.n]
        m = a.mean(1)
        if len(nodes):
            # Repeated input rows induce identical feature rows. Compress the
            # least-squares objective exactly using their multiplicities and
            # target means. The singular values of the centered design are
            # preserved in exact arithmetic; keep the original cutoff.
            if not self._grouped_checked and self.n >= 192 and len(nodes) >= 8:
                self._grouped_checked = True
                _, first, inv, counts = np.unique(self.X[:self.n], axis=0,
                    return_index=True, return_inverse=True, return_counts=True)
                if len(first) <= .65*self.n:
                    root = np.sqrt(counts)
                    target = np.bincount(inv, weights=self.y-self.y.mean()) / root
                    self._grouped_fit = (first, inv, root, target)
            grouped = self._grouped_fit
            if grouped is not None and len(nodes)>=8:
                first, inv, root, target = grouped
                # pick() is also public to internal callers. Do not assume
                # supplied features are functions of X if they differ on a group.
                if np.array_equal(a, a[:, first][:, inv]):
                    centered = (a[:, first]-m[:,None]).T*root[:,None]
                    w = np.linalg.lstsq(centered, target, rcond=1e-11)[0]
                else:
                    w = np.linalg.lstsq((a-m[:,None]).T,self.y-self.y.mean(),rcond=1e-11)[0]
            else:
                centered = (a - m[:, None]).T
                w = np.linalg.lstsq(centered, self.y - self.y.mean(), rcond=1e-11)[0]
        else:
            w = np.array([])
        bias = float(self.y.mean() - w @ m)
        if abs(bias) < 1e-12 * self.scale:
            bias = 0.0
        r = (w @ z[:, self.n :] + bias - self.v) / self.scale
        e = float(np.sqrt(r @ r / len(r)))
        if not np.isfinite(e):
            return
        # Small tie band prevents a long interpolation from displacing a short law.
        size = sum(map(cost, nodes)) + 2 * len(nodes)
        key = (round(e, 10), size, e)
        if self.best is None or key < self.best[0]:
            self.best = (key, Model(list(nodes), w, bias, e))
        if self.guarded:
            previous = self.shortlist.get(size)
            if previous is None or e < previous[0].validation:
                self.shortlist[size] = (Model(list(nodes), w, bias, e), r * r)

    def guarded_pick(self):
        """Prefer a shorter law if its excess loss is small on paired rows."""
        best_size = self.best[0][1]
        winner, loss = self.shortlist[best_size]
        if winner.validation < 1e-9:
            return winner
        for size in sorted(self.shortlist):
            model, candidate = self.shortlist[size]
            excess = candidate - loss
            # A descriptive one-SE rule after adaptive search, not a test or CI.
            if excess.mean() <= excess.std(ddof=1) / np.sqrt(len(excess)):
                return model
        return winner

    def select(self, ids):
        self.pick([self.nodes[j] for j in ids], np.array([self.val[j] for j in ids]))

    def seeds(self):
        xs = range(self.d)
        if self.guarded:
            self.shallow_aliases = []
        for i in xs:
            self.add(i)
        for i in xs:
            for k in range(2, 7):
                self.add(("^", i, float(k)))
            for op in ("sin", "cos", "log", "log1p", "sqrt", "exp"):
                self.add((op, i))
        for i in xs:
            for j in xs:
                if i == j:
                    continue
                for op in ("+", "-", "*", "/", "^"):
                    if j > i or op in ("/", "^"):
                        self.add((op, i, j))
        aliases = self.shallow_aliases
        self.shallow_aliases = None
        self.shallow = len(self.nodes)
        for n in self.nodes[self.d : self.shallow]:
            for op in ("sin", "cos", "log", "log1p", "sqrt", "exp"):
                self.add((op, n))
            self.add(("^", n, 2.0))
        if aliases:
            self.contextualize(aliases)
        # An affine equivalence is not preserved by a nonlinear outer operator.
        # Restore both orientations of subtraction before applying asymmetric ops.
        for i in xs:
            for j in xs:
                if i > j:
                    for op in ("log", "log1p", "sqrt", "exp"):
                        self.add((op, ("-", i, j)))
        # reusable third leaves form extra numerators and denominators
        for n in self.nodes[: self.shallow]:
            if isinstance(n, tuple) and n[0] in ("*", "+", "-"):
                for i in xs:
                    for op in ("+", "-", "*"):
                        self.add((op, n, i))
        # Promote the sum/difference of any two powers of the same variable
        # before composing a unary function. Deduplication happens on outputs.
        for i in xs:
            for k in range(2, 7):
                for j in range(1, k):
                    a = i if j == 1 else ("^", i, float(j))
                    for sign in ("+", "-"):
                        n = (sign, a, ("^", i, float(k)))
                        self.add(n)
                        for op in ("sin", "cos", "log1p", "sqrt", "exp"):
                            self.add((op, n))

    def contextualize(self, aliases):
        """Apply nonlinear contexts before comparing affine output classes."""
        promoted = []
        for alias in aliases:
            for op in ("sin", "cos", "log", "sqrt", "exp"):
                node = (op, alias)
                z = value(node, self.X)[: self.n]
                if not np.isfinite(z).all() or np.max(abs(z)) > 1e15:
                    continue
                delta = z - z.mean()
                length = np.linalg.norm(delta)
                if length > 1e-12:
                    promoted.append((abs(delta @ self.Y) / length, node))
        for _, node in sorted(promoted, key=lambda item: -item[0])[:32]:
            self.add(node)

    def pairs(self):
        # Eliminate offsets by centering, then eliminate two unknown slopes.
        Z = np.asarray(self.val)[:, : self.n]
        Z = Z - Z.mean(1, keepdims=True)
        Z /= np.linalg.norm(Z, axis=1)[:, None]
        y = self.Y / np.sqrt(self.n)
        a = Z @ y
        idx = np.argsort(-abs(a))[:6]
        for j in idx:
            self.select([j])
        if self.best[1].validation < 1e-10:
            return
        # Compare the unresolved part after conditioning on each possible parent.
        pairs = []
        for start in range(0, len(Z), 192):
            c = Z[start : start + 192] @ Z.T
            v = a[start : start + 192, None]
            e = (a - c * v) ** 2 / np.maximum(1 - c * c, 1e-12) + v * v
            e[abs(c) > 1 - 1e-11] = -1
            width = min(16, e.size)
            pos = np.argpartition(e.ravel(), -width)[-width:]
            for k in pos:
                i, j = divmod(int(k), len(a))
                pairs.append((e[i, j], tuple(sorted([i + start, j]))))
        used = set()
        for score, pair in sorted(pairs, reverse=True):
            if pair in used or pair[0] == pair[1]:
                continue
            used.add(pair)
            self.select(pair)
            if self.best[1].validation < 1e-10:
                return
            ids = list(pair)
            for _ in range(4):
                H = Z[ids].T
                Q = np.linalg.qr(H, mode="reduced")[0]
                resid = y - Q @ (Q.T @ y)
                overlap = np.sum((Z @ Q) ** 2, axis=1)
                gain = abs(Z @ resid) / np.sqrt(np.maximum(1 - overlap, 1e-12))
                gain[overlap > 1 - 1e-9] = 0
                j = int(gain.argmax())
                if gain[j] < 1e-10:
                    break
                ids.append(j)
                self.select(ids)
                if self.best[1].validation < 1e-10:
                    return
            if len(used) >= 10:
                break

    def folded(self, ids, op, outer=None):
        # On probe rows, cancel both final gain and offset by taking two
        # differences against the endpoints. Keep only the smallest mismatches.
        labels = self.Y
        piv = np.argsort(labels)[np.linspace(0, self.n - 1, 7, dtype=int)]
        u = (labels[piv] - labels[piv[0]]) / (labels[piv[-1]] - labels[piv[0]])
        Z = np.asarray([self.val[i][piv] for i in ids])
        choices = []
        for start in range(0, len(Z), 128):
            left = Z[start : start + 128]

            def col(j):
                a = OPS[op](left[:, j, None], Z[:, j])
                return OPS[outer](a) if outer else a

            low = col(0)
            span = col(-1) - low
            loss = np.zeros_like(span)
            for j in [1, 3, 5, 2, 4]:
                loss += ((col(j) - low) / span - u[j]) ** 2
            loss[~np.isfinite(loss)] = np.inf
            keep = np.argpartition(loss.ravel(), min(24, loss.size) - 1)[:24]
            for k in keep:
                i, j = divmod(int(k), len(Z))
                if np.isfinite(loss[i, j]):
                    choices.append((loss[i, j], ids[start + i], ids[j]))
        for _, i, j in sorted(choices)[:24]:
            n = (op, self.nodes[i], self.nodes[j])
            if outer:
                n = (outer, n)
            self.pick([n], value(n, self.X)[None, :])
            if self.best[1].validation < 1e-10:
                return

    def promote(self):
        # Look for an unobserved subtree z such that some other feature d
        # explains the remaining target after a scale/offset fit to z.
        # Rank z by its best partner, not its own association with y.
        N = self.shallow
        H = np.array(self.val[:N])[:, : self.n]
        H -= H.mean(1, keepdims=True)
        H /= np.linalg.norm(H, axis=1, keepdims=True)
        y = self.Y / np.sqrt(self.n)
        g = H @ y
        ids = [
            j
            for j, n in enumerate(self.nodes[:N])
            if isinstance(n, int) or n[0] in ("+", "-", "*", "/")
        ]
        a, b = np.triu_indices(len(ids), 1)
        left = np.array(ids)[a]
        right = np.array(ids)[b]
        Z = np.array(self.val[:N])[:, : self.n]
        for op in ("+", "-", "*"):
            raw = OPS[op](Z[left], Z[right])
            for outer in ("sin", "cos", "sqrt", "log", "exp", None):
                A = OPS[outer](raw) if outer else raw.copy()
                ok = np.isfinite(A).all(1) & (abs(A).max(1) < 1e15)
                if not ok.any():
                    continue
                A = A[ok]
                A -= A.mean(1, keepdims=True)
                A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-14)
                c = A @ H.T
                yp = (A @ y)[:, None]
                score = yp**2 + (g - c * yp) ** 2 / np.maximum(1 - c * c, 1e-10)
                for k in np.argpartition(score.ravel(), -min(4, score.size))[-4:]:
                    i, j = divmod(int(k), N)
                    r = np.flatnonzero(ok)[i]
                    n = (op, self.nodes[left[r]], self.nodes[right[r]])
                    if outer:
                        n = (outer, n)
                    self.pick(
                        [n, self.nodes[j]], np.stack([value(n, self.X), self.val[j]])
                    )
                    if self.best[1].validation < 1e-10:
                        return
        # Products of two first-level shapes may be parts of a larger fraction.
        if self.d <= 6:
            prev = len(self.nodes)
            for i, j in zip(left, right):
                self.add(("*", self.nodes[i], self.nodes[j]))
            if len(self.nodes) > prev:
                self.folded(list(range(N)) + list(range(prev, len(self.nodes))), "/")

    def find(self):
        if self.y.std() < 1e-14:
            return self.best[1]
        from .fast import complement

        complement(self)
        if self.best[1].validation < 1e-9:
            return self.best[1]
        from .balance import search as balance

        balance(self)
        if self.best[1].validation < 1e-9:
            return self.best[1]
        from .scale import search as scaled

        scaled(self)
        if self.best[1].validation < 1e-9:
            return self.best[1]
        from .growth import search

        search(self)
        if self.best[1].validation < 1e-9:
            return self.best[1]
        if self.d >= 3:
            from .constants import recover

            recover(self)
            if self.best[1].validation < 1e-7:
                return self.best[1]
        self.seeds()
        if not self.nodes:
            return self.best[1]
        # Validate nested polynomial paths as well as free combinations.
        for i in range(self.d):
            path = [
                j
                for j, n in enumerate(self.nodes)
                if n == i
                or (
                    isinstance(n, tuple)
                    and n[0] == "^"
                    and n[1] == i
                    and isinstance(n[2], float)
                )
            ]
            for k in range(1, len(path) + 1):
                self.select(path[:k])
        # Per-axis expansion without interaction until a branch is justified.
        if self.d > 1:
            for k in range(1, min(6, (self.n - 1) // self.d) + 1):
                ns = list(range(self.d)) + [
                    ("^", i, float(j)) for j in range(2, k + 1) for i in range(self.d)
                ]
                self.pick(ns, np.stack([value(n, self.X) for n in ns]))
        if self.best[1].validation > 1e-10:
            self.pairs()
        for op in ("*", "/"):
            if self.best[1].validation > 1e-10:
                self.folded(range(len(self.nodes)), op)
        for outer in ("sin", "cos", "log", "sqrt", "exp"):
            for op in ("+", "-", "*", "/"):
                if self.best[1].validation > 1e-10:
                    self.folded(range(self.shallow), op, outer)
        if self.best[1].validation > 1e-10 and 2 <= self.d <= 6:
            self.promote()
        return self.best[1]
