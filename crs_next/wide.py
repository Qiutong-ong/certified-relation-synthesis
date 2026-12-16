"""Forecast panels without learning a dense (channels x time)^2 transition matrix."""

import numpy as np


def _clean(x):
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite input: impute from history first")
    return x


def _links(x, k):
    """Prefer links explaining future innovations, with agreement across time splits."""
    n, d = x.shape
    if not k:
        return np.empty((d, 0), int)
    ids = np.linspace(25, n - 98, min(n - 125, 3072)).astype(int)

    def unit(v):
        v = v - v.mean(0)
        return v / np.maximum(np.linalg.norm(v, axis=0), 1.0e-6)

    # Keep only a tile of source x destination scores at once.
    parts = []
    for t in np.array_split(ids, 2):
        parts.append(
            (
                unit(x[t]),
                unit(x[t] - x[t - 6]),
                [unit(x[t + h] - x[t]) for h in (1, 6, 24, 96)],
            )
        )
    links = []
    for start in range(0, d, 64):
        end = min(start + 64, d)
        scores = np.zeros((d, end - start), np.float32)
        for a in [0, 1]:
            for j in range(4):
                c1, c2 = [P[a].T @ P[2][j][:, start:end] for P in parts]
                scores += np.maximum(c1 * c2, 0.0)
        scores[np.arange(start, end), np.arange(end - start)] = -np.inf
        links.append(np.argpartition(-scores, k - 1, axis=0)[:k].T)
    return np.vstack(links)


def _shared_statistics(x, t, j, batch=None):
    """Additive sufficient statistics; no full sampled design for bounded batches."""
    if batch is None:
        z = x[t[:, None] - np.arange(336, 0, -1), j[:, None]]
        y = x[t[:, None] + np.arange(96), j[:, None]]
        return z.T @ z, z.T @ y
    if type(batch) is not int or batch < 1:
        raise ValueError("invalid gram batch size")
    gram = np.zeros((336,336), dtype=np.float64)
    cross = np.zeros((336,96), dtype=np.float64)
    for i in range(0, len(t), batch):
        ti, ji = t[i:i+batch], j[i:i+batch]
        z = x[ti[:, None] - np.arange(336, 0, -1), ji[:, None]]
        y = x[ti[:, None] + np.arange(96), ji[:, None]]
        gram += z.T @ z
        cross += z.T @ y
    return gram, cross


def _ridge(z, y, penalty):
    G = z.T @ z
    G.flat[:: len(G) + 1] += np.float32(penalty * len(z))
    return np.linalg.solve(G, z.T @ y)


def _features(z, p):
    # z [channels,origin,336]
    recent = z[:, :, -1:]
    parts = [
        z[:, :, -12:],
        z[:, :, ::12],
        recent - z[:, :, -p - 1 : -p],
        recent - z[:, :, -1 - min(2 * p, 335) :][:, :, :1],
        z[:, :, -p:].mean(-1, keepdims=True),
        z[:, :, -24:].std(-1, keepdims=True),
        np.abs(recent),
        np.ones_like(recent),
    ]
    own = np.concatenate(parts, axis=-1)
    return own


def _blend(truth, base, corr, mask):
    """A correction must transfer across two consecutive unseen intervals."""

    def gain(a, b, c, m):
        numer = ((a - b) * c * m).sum(axis=1)
        denom = (c * c * m).sum(axis=1)
        return np.clip(numer / (denom + 0.001 * m.sum(axis=1) + 1e-6), 0.0, 1.25)

    mid = truth.shape[1] // 2
    w = [
        gain(*(v[:, s] for v in (truth, base, corr, mask)))
        for s in (slice(None, mid), slice(mid, None))
    ]
    w = 0.6 * np.minimum(*w) + 0.4 * gain(truth, base, corr, mask)
    return w.astype("f")


class _LeadPlan:
    """Frozen executable relation tiles, bound to the fitted coefficient array."""
    def __init__(self, model, gate):
        gate = np.asarray(gate)
        if gate.dtype != np.bool_ or gate.shape != (model.width, 4):
            raise ValueError("expected boolean channel x 4 lead gate")
        self.owner = model.net
        self.owner_links = model.links
        self.active = np.flatnonzero(gate.any(1)) if model.links.shape[1] else np.empty(0, int)
        self.links = model.links[self.active].copy()
        self.groups = []
        for g in range(4):
            idx = np.flatnonzero(gate[self.active, g])
            cols = self.active[idx]
            weights = np.ascontiguousarray(model.net[cols, :, 24*g:24*(g+1)])
            self.groups.append((idx, cols, weights))
        for array in (self.active, self.links, *(a for group in self.groups for a in group)):
            array.setflags(write=False)

    def apply(self, correction, z, trust, period, h):
        # Calculate network features only once for the union of retained targets.
        # The base and local correction are common to both forecast variants.
        if not self.active.size:
            return correction * trust.T[:, :, None] if trust is not None else correction
        net = _network_features(z[self.active, :, -1:], z, None, None, self.links, period)
        if trust is not None:
            neighbor = np.sqrt(trust[:, self.links].mean(axis=2)).T
            correction *= trust.T[:, :, None]
        for g, (idx, cols, weights) in enumerate(self.groups):
            lo, hi = 24*g, min(h,24*(g+1))
            if lo >= hi or not len(cols):
                continue
            delta = net[idx] @ weights[:, :, :hi-lo]
            if trust is not None:
                delta *= trust[:, cols].T[:, :, None]
                correction[cols, :, lo:hi] = (correction[cols, :, lo:hi] + delta) * neighbor[idx, :, None]
            else:
                correction[cols, :, lo:hi] += delta
        return correction


class Wide:
    history = 336
    horizon = 96

    def __init__(self, period=24, neighbors=6):
        if (
            type(period) != int
            or not 1 <= period <= 335
            or type(neighbors) != int
            or neighbors < 0
        ):
            raise ValueError("invalid period or neighbor count")
        self.period = period
        self.neighbors = neighbors
        self.gram_batch = None

    def fit(self, train, validation, mask=None):
        x, v = _clean(train), _clean(validation)
        if (
            x.ndim != 2
            or v.ndim != 2
            or not x.shape[1]
            or x.shape[1] != v.shape[1]
            or len(x) < 600
            or len(v) < 288
        ):
            raise ValueError(
                "expected time x channels, >=600 training and >=288 validation frames"
            )
        mask = np.ones_like(v, bool) if mask is None else np.asarray(mask, bool)
        if mask.shape != v.shape:
            raise ValueError("invalid mask")
        self.width = d = x.shape[1]
        self.bounds = x.min(0), x.max(0)
        self.links = _links(x, min(self.neighbors, d - 1))
        rng = np.random.default_rng(2026)
        t = rng.integers(336, len(x) - 95, 100000)
        j = rng.integers(0, d, len(t))
        gram, cross = _shared_statistics(x, t, j, self.gram_batch)
        # Fit a shared temporal response and choose regularization using past validation only.
        seq = np.concatenate([x[-336:], v], axis=0)
        valid = np.arange(0, len(v) - 95, max(2, (len(v) - 96) // 192))
        times = rng.choice(
            np.arange(336, len(x) - 95), min(1536, len(x) - 431), replace=False
        )
        times.sort()
        val_t = rng.choice(valid, 4096)
        val_j = rng.integers(d, size=len(val_t))
        a = seq[val_t[:, None] + np.arange(336), val_j[:, None]]
        b = v[val_t[:, None] + np.arange(96), val_j[:, None]]
        valid_mask = mask[val_t[:, None] + np.arange(96), val_j[:, None]]
        candidates = [
            np.linalg.solve(gram + lam * 100000 * np.eye(336), cross).astype("f")
            for lam in [0.0001, 0.01, 0.1]
        ]
        self.shared = min(
            candidates, key=lambda w: np.sum(((a @ w - b) * valid_mask) ** 2)
        )
        self.local = []
        self.net = []
        self.lw = []
        self.nw = []
        # Read just selected lags of connected channels in the training pass.
        xx = np.ascontiguousarray(x.T)
        seq = np.ascontiguousarray(seq.T)

        def batch(mat, idx, cols):
            z = mat[cols[:, None, None], idx[None, :, None] - np.arange(336, 0, -1)]
            # Tiny views of neighboring histories, never a full 4-D copy.
            windows = np.lib.stride_tricks.sliding_window_view(mat, 336, axis=1)
            return z, _sparse_features(
                z, windows, idx - 336, self.links[cols], self.period
            )

        for begin in range(0, d, 16):
            cols = np.arange(begin, min(begin + 16, d))
            z, (own, net) = batch(xx, times, cols)
            target = xx[cols[:, None, None], times[None, :, None] + np.arange(96)]
            res = target - z @ self.shared
            A = np.stack([_ridge(q, r, 0.035) for q, r in zip(own, res)])
            B = (
                np.stack([_ridge(q, r, 0.12) for q, r in zip(net, res - own @ A)])
                if net.shape[-1]
                else np.zeros((len(cols), 0, 96), "f")
            )
            z, (own, net) = batch(seq, valid + 336, cols)
            idx = valid[:, None] + np.arange(96)
            truth = v.T[cols[:, None, None], idx]
            keep = mask.T[cols[:, None, None], idx]
            base = z @ self.shared
            loc = own @ A
            lw = _blend(truth, base, loc, keep)
            nw = _blend(truth, base + lw[:, None] * loc, net @ B, keep)
            self.local.append(A)
            self.net.append(B)
            self.lw.append(lw)
            self.nw.append(nw)
        self.local = np.concatenate(self.local) * np.concatenate(self.lw)[:, None, :]
        self.net = np.concatenate(self.net) * np.concatenate(self.nw)[:, None, :]
        self.lw = self.nw = None
        # Immutable bytes-backed buffers prevent stale compiled relation plans.
        self.net = np.frombuffer(self.net.tobytes(), dtype=self.net.dtype).reshape(self.net.shape)
        self.links = np.frombuffer(self.links.tobytes(), dtype=self.links.dtype).reshape(self.links.shape)
        return self

    def compile_leads(self, gate):
        return _LeadPlan(self, gate)

    def rollout(self, history, horizon=96, *, block=96, coupled=True, adaptive=True, relation_gate=None):
        if (
            type(block) != int
            or not 1 <= block <= 96
            or type(horizon) != int
            or horizon < 1
        ):
            raise ValueError("invalid rollout length")
        x = _clean(history)
        if x.ndim != 3 or x.shape[1:] != (336, self.width) or not len(x):
            raise ValueError("expected batch x 336 x channels")
        plan = relation_gate if isinstance(relation_gate, _LeadPlan) else None
        if plan is not None and (plan.owner is not self.net or plan.owner_links is not self.links):
            raise ValueError("relation plan belongs to another fitted model")
        if plan is not None:
            gate = np.zeros(self.width, bool)
        elif relation_gate is not None:
            gate = np.asarray(relation_gate)
            if gate.dtype != np.bool_ or gate.shape != (self.width,):
                raise ValueError("relation_gate must be a boolean per channel")
        else:
            gate = np.full(self.width, bool(coupled))
        active = np.flatnonzero(gate) if self.links.shape[1] else np.empty(0, int)
        chunks = []
        for first in range(0, horizon, block):
            h = min(block, horizon - first)
            z = np.ascontiguousarray(x.transpose(2, 0, 1))
            own = _features(z, self.period)
            base = z @ self.shared[:, :h]
            correction = own @ self.local[:, :, :h]
            if active.size == self.width:
                net = _network_features(z, z, None, None, self.links, self.period)
                correction += net @ self.net[:, :, :h]
            elif active.size:
                net = _network_features(z[active, :, -1:], z, None, None, self.links[active], self.period)
                correction[active] += net @ self.net[active, :, :h]
            lo, hi = self.bounds
            if adaptive:
                # A new operating range invalidates the fitted correction first.
                scale = np.maximum(hi - lo, 1.0e-6)
                left = x.min(1)
                right = x.max(1)
                beyond = np.maximum(0.0, np.maximum(lo - left, right - hi)) / scale
                trust = 1 / (1 + 12 * beyond**2)
                if active.size == self.width:
                    trust *= np.sqrt(trust[:, self.links].mean(axis=2))
                elif active.size:
                    trust[:, active] *= np.sqrt(trust[:, self.links[active]].mean(axis=2))
                if plan is None:
                    correction *= trust.T[:, :, None]
                lo = np.minimum(lo, left)[:, None, :]
                hi = np.maximum(hi, right)[:, None, :]
            if plan is not None:
                correction = plan.apply(correction, z, trust if adaptive else None, self.period, h)
            y = np.clip((base + correction).transpose(1, 2, 0), lo, hi)
            chunks.append(y)
            if first + h < horizon:
                x = np.concatenate([x[:, h:], y], axis=1)
        return np.concatenate(chunks, axis=1)


def _sparse_features(z, windows, indices, links, p):
    own = _features(z, p)
    return own, _network_features(z, z, windows, indices, links, p)


def _network_features(z, sources, windows, indices, links, p):
    if not links.shape[1]:
        return z[:, :, :0]

    def lag(k):
        if windows is None:
            return sources[links, :, -k].transpose(0, 2, 1)
        return windows[links[:, None, :], indices[None, :, None], -k]

    f = [lag(k) for k in (1, 3, 6, 12, 24, p + 1)]
    f.extend([f[0] - z[:, :, -1:], f[0] - f[5], sum(lag(k) for k in range(1, 7)) / 6])
    return np.concatenate(f, axis=2)


class PeriodicWide:
    """Learn a calendar response only where its departure from the daily cycle repeats."""

    def __init__(self, period=24, neighbors=6):
        self.core = Wide(period, neighbors)
        self.period = period

    def fit_calendar(self, train):
        x = _clean(train)
        period = self.period
        span = period * 7
        if len(x) < 4 * span or x.ndim != 2:
            raise ValueError("need four complete cycles")
        full = x[: len(x) // span * span].reshape(-1, span, x.shape[1])

        def estimate(block):
            weekly = block.mean(0)
            # Smooth sub-hourly sampling noise, preserving period wraparound.
            r = max(0, period // 96)
            if r:
                weekly = (
                    sum(
                        np.roll(weekly, i, axis=0) * (r + 1 - abs(i))
                        for i in range(-r, r + 1)
                    )
                    / (r + 1) ** 2
                )
            daily = weekly.reshape(7, period, -1).mean(0)
            return np.tile(daily, (7, 1)), weekly - np.tile(daily, (7, 1))

        def trust(a, b):
            similarity = (a * b).mean(0)
            mismatch = ((a - b) ** 2).mean(0)
            return np.clip(
                similarity / (np.maximum(similarity, 0.0) + 0.25 * mismatch + 1e-5),
                0,
                1,
            )

        d1, w1 = estimate(full[::2])
        d2, w2 = estimate(full[1::2])
        daily, weekly = estimate(full)
        self.calendar = (daily * trust(d1, d2) + weekly * trust(w1, w2)).astype("f")
        residual = x - self.calendar[np.arange(len(x)) % span]
        self.scale = np.maximum(0.08, residual.std(0))
        self.bounds = x.min(0), x.max(0)
        return residual / self.scale

    def fit(self, train, validation, mask=None):
        x, v = _clean(train), _clean(validation)
        normalized = self.fit_calendar(x)
        span = len(self.calendar)
        y = v - self.calendar[(len(x) + np.arange(len(v))) % span]
        self.core.fit(normalized, y / self.scale, mask)
        return self

    def rollout(self, history, origins, horizon=96, *, block=96, coupled=True, relation_gate=None):
        x = _clean(history)
        if x.ndim != 3 or x.shape[1:] != (336, self.core.width):
            raise ValueError("history shape mismatch")
        t = np.asarray(origins)
        if t.shape != (len(x),) or t.dtype.kind not in "iu" or np.any(t < 336):
            raise ValueError("supply the index of the first forecast step")
        idx = t.astype(np.int64)[:, None]
        z = x - self.calendar[(idx + np.arange(-336, 0)) % len(self.calendar)]
        y = self.core.rollout(z / self.scale, horizon, block=block, coupled=coupled, relation_gate=relation_gate)
        output = (
            y * self.scale
            + self.calendar[(idx + np.arange(horizon)) % len(self.calendar)]
        )
        return np.clip(
            output,
            np.minimum(self.bounds[0], x.min(1))[:, None],
            np.maximum(self.bounds[1], x.max(1))[:, None],
        )
