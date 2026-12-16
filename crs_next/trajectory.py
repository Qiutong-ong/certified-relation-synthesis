"""Trajectory fitting on noisy, ragged sequences with a scalar recorded control."""

from itertools import combinations

import numpy as np

from crs_v05 import Model

from .world import World, design


def wrap(x, angles):
    if angles:
        x[..., list(angles)] = (x[..., list(angles)] + np.pi) % (2 * np.pi) - np.pi
    return x


def flatten(episodes, angles=()):
    X, D = [], []
    for s, u in episodes:
        s = np.asarray(s, float)
        u = np.asarray(u, float)
        if s.ndim != 2 or len(s) < 2 or u.shape != (len(s) - 1,) or not s.shape[1]:
            raise ValueError("expected states T+1 by d and actions T")
        if not np.isfinite(s).all() or not np.isfinite(u).all():
            raise ValueError("nonfinite trajectory")
        if any(type(k) != int or k < 0 or k >= s.shape[1] for k in angles):
            raise ValueError("invalid angle")
        X.append(np.column_stack((s[:-1], u)))
        D.append(wrap(np.diff(s, axis=0), angles))
    return np.vstack(X), np.vstack(D)


def windows(lengths):
    # Rows never cross a reset. Short and long windows suppress different error modes.
    starts = np.cumsum([0, *lengths[:-1]])
    for h in [1, 4, 9]:
        inds = np.concatenate(
            [
                b + np.arange(0, max(0, n - h + 1), max(1, h // 3))
                for b, n in zip(starts, lengths)
            ]
        )
        if len(inds):
            w = np.sin(np.pi * (np.arange(h) + 1) / (h + 1))
            yield inds[:, None] + np.arange(h), w / np.linalg.norm(w)


def collapse(a, blocks):
    return np.concatenate([np.einsum("nhd,h->nd", a[idx], w) for idx, w in blocks])


def basis(d):
    nodes = [1.0, *range(d)]
    for j in range(d - 1):
        for k in (1.0, 2.0, 3.0):
            nodes.extend((op, ("*", k, j)) for op in ("sin", "cos"))
    nodes.extend(("*", i, j) for i, j in combinations(range(d), 2))
    return nodes


def robust(a, b, rounds=4):
    coef = np.linalg.lstsq(a, b, rcond=1e-7)[0]
    for _ in range(rounds):
        r = abs(a @ coef - b)
        scale = max(np.median(r) * 3, 1e-12)
        wt = 1 / np.sqrt(1 + (r / scale) ** 2)
        coef = np.linalg.lstsq(a * wt[:, None], b * wt, rcond=1e-7)[0]
    return coef


def candidates(A, y, H, z):
    # Rank one- and two-term laws on held-out integrated displacements.
    G = A.T @ A
    u = A.T @ y
    J = H.T @ H
    v = H.T @ z
    scores = []
    for i in range(len(u)):
        for j in range(i + 1):
            if i == j:
                a = u[i] / max(G[i, i], 1e-16)
                b = 0.0
            else:
                det = G[i, i] * G[j, j] - G[i, j] ** 2
                if det <= 1e-7 * G[i, i] * G[j, j]:
                    continue
                a = (u[i] * G[j, j] - u[j] * G[i, j]) / det
                b = (u[j] * G[i, i] - u[i] * G[i, j]) / det
            loss = (
                a * a * J[i, i]
                + b * b * J[j, j]
                + 2 * (a * b * J[i, j] - a * v[i] - b * v[j])
            )
            scores.append((loss, (i,) if i == j else (i, j)))
    choices = [idx for _, idx in sorted(scores)[:16]]
    # Also grow expressions with cross terms from the best pairs.
    for start in choices[:3]:
        ids = list(start)
        for _ in range(4):
            residual = y - A[:, ids] @ robust(A[:, ids], y, 1)
            strength = abs(residual @ A) / np.sqrt(np.maximum(np.diag(G), 1e-18))
            strength[ids] = -1
            ids.append(int(np.argmax(strength)))
            choices.append(tuple(ids))
    return choices


def rollout(model, initial, actions, angles=()):
    state = np.array(initial, float, copy=True)
    actions = np.asarray(actions, float)
    if (
        state.ndim != 2
        or actions.ndim != 2
        or actions.shape[0] != len(state)
        or not actions.shape[1]
    ):
        raise ValueError("expected batched states and batched actions")
    if not np.isfinite(state).all() or not np.isfinite(actions).all():
        raise ValueError("nonfinite rollout input")
    out = []
    for u in actions.T:
        state = wrap(model.step(np.column_stack((state, u))), angles)
        if not np.isfinite(state).all():
            raise ArithmeticError("nonfinite rollout")
        out.append(state.copy())
    return np.stack(out, axis=1)


class Trajectory:
    """Fit a state transition from a list of (states[T+1,D], actions[T]) pairs."""

    def __init__(self, episodes, angles=(), *, refine=True):
        episodes = list(episodes)
        if len(episodes) < 10:
            raise ValueError("need at least 10 independent trajectories")
        self.angles = tuple(angles)
        if len(set(self.angles)) != len(self.angles):
            raise ValueError("repeated angle")
        cut = int(0.8 * len(episodes))
        x, d = flatten(episodes, self.angles)
        lengths = [len(u) for _, u in episodes]
        n = sum(lengths[:cut])
        if n < 120:
            raise ValueError("insufficient training transitions")
        self.base = None
        self.width = x.shape[1]
        nodes = basis(self.width)
        phi = design(x, nodes)
        nxt = x[:, :-1] + d
        allcols = np.column_stack([phi, nxt, d])
        train = collapse(allcols[:n], list(windows(lengths[:cut])))
        valid = collapse(allcols[n:], list(windows(lengths[cut:])))
        q = len(nodes)
        p = d.shape[1]
        self.models = []
        self.links = {}
        self.lo = np.full(p, -np.inf)
        self.hi = np.full(p, np.inf)
        for k in range(p):
            y = train[:, q + p + k]
            z = valid[:, q + p + k]

            def fit(ids, y=y, z=z):
                a = train[:, ids]
                w = robust(a, y)
                residual = valid[:, ids] @ w - z
                loss = np.mean(
                    np.minimum(residual**2, (np.median(abs(residual)) * 6 + 1e-10) ** 2)
                )
                return loss * (1 + 0.018 * len(ids)), ids, w

            sets = candidates(train[:, :q], y, valid[:, :q], z)
            best = min((fit(ids) for ids in sets), key=lambda t: t[0])
            # A position update may depend on either endpoint of another coordinate.
            links = [fit((j,)) for r in range(p) if r != k for j in (1 + r, q + r)]
            if links:
                loss, (j,), w = min(links, key=lambda t: t[0])
                if loss <= best[0] * 1.04 + 1e-17 and loss < 0.32 * np.mean(z * z):
                    self.links[k] = (j - 1 if j < q else j - q, float(w[0]), j >= q)
            score, ids, w = best
            self.models.append(Model([nodes[i] for i in ids], w, 0.0, float(score)))
        # Only infer a saturation edge if repeated overshoot has a stable upper tail.
        for k, m in enumerate(self.models):
            if k in self.angles or k in self.links:
                continue
            raw = x[:n, k] + m.predict(x[:n])
            for sign in [-1, 1]:
                ob = sign * nxt[:n, k]
                pred = sign * raw
                err = pred - ob
                noise = np.median(abs(err)) * 1.48
                # Robustly compare clipped and unrestricted residuals in the outer tail.
                tail = pred > np.quantile(pred, 0.975)
                u, v = pred[tail], ob[tail]
                floor = max(noise, 1e-7 * np.std(ob), 1e-12)

                def cost(diff, floor=floor):
                    return np.log1p((diff / floor) ** 2).sum()

                opts = np.unique(
                    np.r_[
                        np.quantile(v, [0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0]),
                        np.quantile(u, [0.8, 0.9, 0.95, 0.98]),
                    ]
                )
                losses = [cost(np.minimum(u, t) - v) for t in opts]
                bestcap = opts[np.argmin(losses)]
                if cost(u - v) - min(losses) > 7 and (u > bestcap).sum() >= 2:
                    (self.hi if sign > 0 else self.lo)[k] = sign * bestcap
        # Preserve richer rational laws for essentially deterministic trajectories.
        deterministic = (
            len(x) > 300
            and np.max(np.std(d, 0) / np.maximum(x[:, :-1].std(0), 1e-10)) < 4
        )
        if deterministic and (
            any(m.validation < 1e-11 for m in self.models)
            or any(
                np.std(d[:, k] - r * (nxt[:, j] if end else x[:, j])) < 1e-7
                for k, (j, r, end) in self.links.items()
            )
        ):
            base = World(x[:n], d[:n])
            err = wrap(base.step(x[n:]) - nxt[n:], self.angles)
            if np.max(err.std(0) / np.maximum(d.std(0), 1e-10)) < 1e-4:
                self.base = base

        if self.base is None and refine:
            self._refine(episodes[:cut])

    def _refine(self, episodes):
        # Eliminate one latent starting-state correction per short sequence.
        h = 12
        seq = [
            (s[i : i + h + 1], u[i : i + h])
            for s, u in episodes
            for i in range(0, len(u) - h + 1, h)
        ]
        if len(seq) < 20:
            return
        states, actions = map(np.stack, zip(*seq))
        scale = np.maximum(states.reshape(-1, states.shape[-1]).std(0), 1e-9)
        start = states[:, 0].copy()
        params = []
        for k, m in enumerate(self.models):
            if k in self.links:
                params.append(("link", k, 0))
            else:
                params.extend(("coef", k, j) for j in range(len(m.weights)))
            for side in ("lo", "hi"):
                if np.isfinite(getattr(self, side)[k]):
                    params.append((side, k, 0))

        def get(item):
            kind, k, j = item
            if kind == "coef":
                return self.models[k].weights[j]
            if kind == "link":
                return self.links[k][1]
            return getattr(self, kind)[k]

        def setval(item, v):
            kind, k, j = item
            if kind == "coef":
                self.models[k].weights[j] = v
            elif kind == "link":
                r, _, e = self.links[k]
                self.links[k] = (r, v, e)
            else:
                getattr(self, kind)[k] = v

        def sim(initial):
            return np.concatenate(
                [initial[:, None, :], self.rollout(initial, actions)], axis=1
            )

        def norm(diff):
            return (wrap(diff, self.angles) / scale).reshape(len(start), -1)

        for _ in range(4):
            base = sim(start)
            r = norm(states - base)
            loss_scale = max(0.00001, 2.5 * np.median(np.abs(r[:, len(scale) :])))
            weights = 1 / np.sqrt(1 + (r / loss_scale) ** 2)
            slopes = []
            for direction in np.eye(len(scale)):
                slopes.append(norm(sim(start + direction * scale * 1e-6) - base) / 1e-6)
            for item in params:
                v = get(item)
                eps = max(1e-8, abs(v) * 1e-6)
                setval(item, v + eps)
                slopes.append(norm(sim(start) - base) / eps)
                setval(item, v)
            J = np.stack(slopes, axis=-1) * weights[:, :, None]
            U = J[:, :, : len(scale)]
            V = J[:, :, len(scale) :]
            W = np.concatenate([V, (r * weights)[:, :, None]], axis=2)
            Ut = U.transpose(0, 2, 1)
            T = np.linalg.solve(Ut @ U + 1e-8 * np.eye(len(scale)), Ut @ W)
            Q = (W - U @ T).reshape(-1, len(params) + 1)
            step = np.linalg.lstsq(Q[:, :-1], Q[:, -1], rcond=1e-7)[0]
            delta = T[:, :, -1] - T[:, :, :-1] @ step
            orig = [get(item) for item in params]
            for rate in (1.0, 0.5, 0.25):
                for item, v, a in zip(params, orig, step):
                    setval(item, v + a * rate)
                trial = start + rate * scale * delta
                if np.linalg.norm(norm(states - sim(trial)) * weights) < np.linalg.norm(
                    r * weights
                ):
                    start = trial
                    break
            else:
                for item, v in zip(params, orig):
                    setval(item, v)
                break

    def step(self, x):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != self.width or not np.isfinite(x).all():
            raise ValueError("invalid state/action")
        if self.base is not None:
            return wrap(self.base.step(x), self.angles)
        y = x[:, :-1] + np.column_stack([m.predict(x) for m in self.models])
        np.clip(y, self.lo, self.hi, out=y)
        raw = y.copy()
        for k, (j, r, end) in self.links.items():
            y[:, k] = x[:, k] + r * (raw[:, j] if end else x[:, j])
        return wrap(y, self.angles)

    def rollout(self, initial, actions):
        return rollout(self, initial, actions, self.angles)

    def condition(self, observations, actions, scale):
        """Estimate the current state using only a recorded prefix, shape [B,T+1,D]."""
        obs = np.asarray(observations, float)
        u = np.asarray(actions, float)
        scale = np.asarray(scale, float)
        if (
            obs.ndim != 3
            or u.shape != (len(obs), obs.shape[1] - 1)
            or obs.shape[1] < 2
            or scale.shape != (self.width - 1,)
            or obs.shape[2] != len(scale)
            or not np.isfinite(obs).all()
            or not np.isfinite(scale).all()
            or (scale <= 0).any()
        ):
            raise ValueError("invalid history or scale")

        def sim(x):
            return np.concatenate([x[:, None, :], self.rollout(x, u)], axis=1)

        def norm(diff):
            return (wrap(diff, self.angles) / scale).reshape(len(obs), -1)

        x = obs[:, 0].copy()
        for _ in range(4):
            path = sim(x)
            r = norm(obs - path)
            J = np.stack(
                [
                    norm(sim(x + 1e-6 * scale * v) - path) / 1e-6
                    for v in np.eye(len(scale))
                ],
                axis=-1,
            )
            w = 1 / (
                1
                + (r / np.maximum(1e-7, 4 * np.median(abs(r), axis=1, keepdims=True)))
                ** 2
            )
            T = (w[:, :, None] * J).transpose(0, 2, 1)
            step = np.linalg.solve(
                T @ J + 1e-7 * np.eye(len(scale)), T @ r[:, :, None]
            )[:, :, 0]
            trial = x + step * scale
            good = (w * norm(obs - sim(trial)) ** 2).sum(1) < (w * r * r).sum(1)
            x[good] = trial[good]
        return sim(x)[:, -1]


class EventGuard:
    """Infer exact repeated boundary/reset events from separate recorded trajectories."""

    def __init__(self, model, episodes, angles=(), support=4):
        if support < 2:
            raise ValueError("need independent repeats")
        self.model = model
        self.events = []
        samples = [np.asarray(s, float)[1:] for s, _ in episodes]
        data = np.vstack(samples)
        if data.ndim != 2 or not np.isfinite(data).all():
            raise ValueError("invalid calibration states")
        self.width = data.shape[1]
        for k, x in enumerate(data.T):
            if k in angles or np.ptp(x) == 0:
                continue
            for sign in (1, -1):
                bound = float(sign * np.max(sign * x))
                if sum(np.any(s[:, k] == bound) for s in samples) < support:
                    continue
                hits = data[x == bound]
                fixed = np.flatnonzero(np.ptp(hits, axis=0) == 0)
                self.events.append((k, sign, bound, fixed, hits[0, fixed]))

    def step(self, x):
        y = self.model.step(x)
        if y.ndim != 2 or y.shape[1] != self.width:
            raise ValueError("calibration width mismatch")
        raw = y.copy()
        for k, sign, bound, fixed, values in self.events:
            crossed = sign * (raw[:, k] - bound) >= 0
            y[np.ix_(crossed, fixed)] = values
        return y
