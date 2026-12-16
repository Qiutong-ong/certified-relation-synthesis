"""Batched history assimilation, adaptive rollout scheduling and prefix risk control."""

from dataclasses import dataclass

import numpy as np

from .trajectory import wrap


def finite(x):
    x = np.asarray(x, float)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite data")
    return x


@dataclass(frozen=True)
class Origin:
    state: np.ndarray
    directions: np.ndarray
    noise: np.ndarray


class Horizon:
    def __init__(self, model, training_states):
        x = finite(training_states)
        if x.ndim != 2 or x.shape[1] != model.width - 1 or len(x) < 10:
            raise ValueError("invalid training states")
        self.model = model
        self.angles = model.angles
        self.scale = x.std(0)
        if np.any(self.scale < 1e-10):
            raise ValueError("constant state")
        self.bounds = np.quantile(x, [0.001, 0.999], axis=0)

    def estimate(self, observations, actions):
        """Linearize every recorded edge at once, then solve for a shared start."""
        s, u = finite(observations), finite(actions)
        if (
            s.ndim != 3
            or s.shape[2] != len(self.scale)
            or s.shape[1] < 3
            or u.shape != (len(s), s.shape[1] - 1)
            or not len(s)
        ):
            raise ValueError("need B x (T+1) x D observations with B x T actions")
        b, t, d = s.shape
        I = np.eye(d)
        probes = (
            s[:, :-1, None, :]
            + np.vstack([np.zeros(d), I])[None, None, :, :] * self.scale * 1e-6
        )
        x = np.concatenate(
            [probes, np.broadcast_to(u[:, :, None, None], probes.shape[:-1] + (1,))],
            axis=-1,
        )
        path = self.model.step(x.reshape(-1, d + 1)).reshape(probes.shape)
        jac = (
            wrap(path[:, :, 1:] - path[:, :, :1], self.angles) / (self.scale * 1e-6)
        ).swapaxes(-1, -2)
        offset = wrap(path[:, :, 0] - s[:, 1:], self.angles) / self.scale
        J = np.broadcast_to(I, (b, d, d)).copy()
        bias = np.zeros((b, d, 1))
        A = [J]
        C = [bias]
        for k in range(t - 1):
            J = jac[:, k] @ J
            bias = jac[:, k] @ bias + offset[:, k, :, None]
            A.append(J)
            C.append(bias)
        M = np.concatenate(A, axis=1)
        c = np.concatenate(C, axis=1)
        weights = np.ones_like(c)
        for _ in range(3):
            L = (M * weights).transpose(0, 2, 1)
            precision = L @ M + 1e-9 * I
            correction = np.linalg.solve(precision, -L @ c)
            r = M @ correction + c
            noise = np.maximum(1e-6, np.median(abs(r), axis=1, keepdims=True) * 1.56)
            weights = 1 / (1 + (r / (3 * noise)) ** 2)
        mean = wrap(
            s[:, -1] + self.scale * (J @ correction + bias)[:, :, 0], self.angles
        )
        # Columns of J L^-T transport the initial uncertainty to the last observation.
        directions = np.linalg.solve(
            np.linalg.cholesky(precision), J.transpose(0, 2, 1)
        )
        directions *= noise * self.scale
        return Origin(finite(mean), finite(directions), noise[:, 0, 0])

    def _start(self, origin):
        mean = finite(origin.state)
        if mean.ndim != 2 or not len(mean) or mean.shape[1] != len(self.scale):
            raise ValueError("invalid state")
        rays = finite(origin.directions)
        if rays.shape != (len(mean), len(self.scale), len(self.scale)):
            raise ValueError("invalid probes")
        return np.concatenate(
            (mean[:, None], mean[:, None] + rays, mean[:, None] - rays), axis=1
        )

    def _advance(self, cloud, u):
        b, n, d = cloud.shape
        x = np.concatenate(
            [cloud, np.broadcast_to(u[:, None, None], (b, n, 1))], axis=2
        )
        cloud = finite(self.model.step(x.reshape(-1, d + 1))).reshape(b, n, d)
        delta = wrap(cloud[:, 1:] - cloud[:, :1], self.angles) / self.scale
        spread = np.sqrt((delta**2).sum((1, 2)) / (2 * d))
        z = cloud[:, 0]
        over = np.maximum(self.bounds[0] - z, z - self.bounds[1])
        novelty = np.linalg.norm(np.maximum(over, 0) / self.scale, axis=1)
        return cloud, spread, novelty

    def forecast(self, origin, actions, *, budget=None, mode="adaptive", block=4):
        """Only simulate issued steps. A budget counts complete bundles, not individual probes."""
        cloud = self._start(origin)
        u = finite(actions)
        if u.ndim != 2 or len(u) != len(cloud) or not u.shape[1]:
            raise ValueError("invalid future controls")
        b, h = u.shape
        if budget is None:
            budget = b * h
        if (
            type(budget) != int
            or not b <= budget <= b * h
            or type(block) != int
            or block < 1
            or mode not in ("adaptive", "equal", "spread")
        ):
            raise ValueError("invalid policy or budget")
        out = np.full((b, h, len(self.scale)), np.nan)
        scores = np.full((b, h, 3), np.nan)
        lengths = np.zeros(b, int)
        priority = np.zeros(b)
        peak = np.zeros(b)
        exposure = np.zeros(b)
        left = budget
        while left:
            available = np.flatnonzero(lengths < h)
            if mode == "equal" or left == b * h - int(lengths.sum()):
                ids = available
                steps = 1
            else:
                batch = max(1, b // 4)
                ids = available[np.argsort(priority[available], kind="stable")[:batch]]
                steps = block if lengths.min() > 0 else 1
                if not lengths.any():
                    ids = available
            for _ in range(steps):
                ids = ids[lengths[ids] < h][:left]
                if not len(ids):
                    break
                t = lengths[ids]
                next_cloud, s, n = self._advance(cloud[ids], u[ids, t])
                cloud[ids] = next_cloud
                out[ids, t] = next_cloud[:, 0]
                peak[ids] = np.maximum(peak[ids], s)
                exposure[ids] += n * n
                risk = np.sqrt(
                    peak[ids] ** 2 + (0.0008 * (t + 1)) ** 2 + 0.0004 * exposure[ids]
                )
                scores[ids, t] = np.column_stack((s, n, risk))
                priority[ids] = risk if mode == "adaptive" else peak[ids]
                lengths[ids] += 1
                left -= len(ids)
        return out, scores, lengths


@dataclass(frozen=True)
class PrefixGate:
    threshold: float
    horizon: int
    tolerance: float
    alpha: float

    def __post_init__(self):
        if (
            np.isnan(self.threshold)
            or type(self.horizon) != int
            or self.horizon < 1
            or not 0 < self.tolerance < np.inf
            or not 0 < self.alpha < 1
        ):
            raise ValueError("invalid prefix gate")

    @classmethod
    def fit(cls, scores, errors, *, tolerance=0.2, alpha=0.1):
        s, e = finite(scores), finite(errors)
        if (
            s.ndim != 2
            or not s.size
            or s.shape != e.shape
            or np.any(e < 0)
            or not 0 < alpha < 1
            or not 0 < tolerance < np.inf
        ):
            raise ValueError("invalid calibration")
        s = np.maximum.accumulate(s, axis=1)
        first = np.min(np.where(e > tolerance, s, np.inf), axis=1)
        k = int(np.floor((len(s) + 1) * alpha))
        threshold = float(np.partition(first, k - 1)[k - 1]) if k else -np.inf
        return cls(threshold, s.shape[1], tolerance, alpha)

    def lengths(self, scores):
        s = finite(scores)
        if s.ndim != 2 or s.shape[1] != self.horizon:
            raise ValueError("horizon changed")
        return (np.maximum.accumulate(s, axis=1) < self.threshold).sum(1)


def risk_curve(scores, noise, age):
    """Spread plus amplification of residual model error on low-noise histories."""
    s = scores[..., 0]
    n = scores[..., 1]
    return (
        s * np.sqrt(1 + (0.003 * np.sqrt(age) / np.maximum(noise[:, None], 0.005)) ** 2)
        + 0.006 * n
        + 0.00004 * age
    )


class Planner:
    def __init__(self, engine, *, native=False):
        self.engine = engine
        self.kernel = None
        if native:
            from .nativepath import NativePath

            self.kernel = NativePath(engine)

    def chunk(self, z, u):
        if self.kernel:
            return self.kernel.chunk(z, u)
        blocks = []
        for a in u.T:
            z, s, n = self.engine._advance(z, a)
            blocks.append(np.column_stack([z[:, 0], s, n]))
        return z, np.stack(blocks, axis=1)

    def calibrate(self, origin, actions, truth, *, tolerance=0.15, alpha=0.1):
        path, score, _, _ = self.predict(origin, actions)
        truth = finite(truth)
        if truth.shape != path.shape:
            raise ValueError("calibration truth shape")
        delta = wrap(path - truth, self.engine.angles) / self.engine.scale
        return PrefixGate.fit(
            score, np.sqrt(np.mean(delta**2, axis=-1)), tolerance=tolerance, alpha=alpha
        )

    def predict(self, origin, actions, *, mode="risk", budget=None, gate=None, block=8):
        """Return path, prefix scores, lengths and work, counting stopped probes."""
        cloud = self.engine._start(origin)
        noise = finite(origin.noise)
        u = finite(actions)
        if (
            u.ndim != 2
            or len(u) != len(cloud)
            or not u.shape[1]
            or noise.shape != (len(u),)
            or np.any(noise < 0)
        ):
            raise ValueError("invalid planning input")
        b, h = u.shape
        if gate is not None and (gate.horizon != h or mode != "risk"):
            raise ValueError("incompatible gate")
        if budget is None:
            budget = b * h
        if (
            type(budget) != int
            or not b <= budget <= b * h
            or type(block) != int
            or block < 1
            or mode not in ("equal", "spread", "risk")
        ):
            raise ValueError("invalid policy")
        if self.kernel and gate is not None and budget == b * h:
            return self.kernel.chunk(cloud, u, noise=noise, cutoff=gate.threshold)
        out = np.full((b, h, cloud.shape[-1]), np.nan)
        scores = np.full((b, h), np.nan)
        lengths = np.zeros(b, int)
        live = np.ones(b, bool)
        priority = np.zeros(b)
        used = 0
        while used < budget and live.any():
            active = np.flatnonzero(live)
            left = budget - used
            if mode == "equal" or not used or budget == b * h:
                ids = active[:left]
            else:
                ids = active[
                    np.argsort(priority[active], kind="stable")[
                        : min(left, max(1, b // 4))
                    ]
                ]
            k = min(int(h - lengths[ids].max()), left // len(ids))
            if gate is not None or (mode != "equal" and budget < b * h):
                k = min(k, block)
            t = lengths[ids, None] + np.arange(k)
            z, values = self.chunk(cloud[ids], u[ids[:, None], t])
            used += len(ids) * k
            cloud[ids] = z
            r = (
                values[:, :, -2]
                if mode == "spread"
                else risk_curve(values[:, :, -2:], noise[ids], t + 1)
            )
            peak = np.maximum.accumulate(np.maximum(priority[ids, None], r), axis=1)
            priority[ids] = peak[:, -1]
            allow = (
                np.ones_like(t, dtype=bool) if gate is None else peak < gate.threshold
            )
            out[ids[:, None], t] = np.where(
                allow[:, :, None], values[:, :, :-2], np.nan
            )
            scores[ids[:, None], t] = peak
            lengths[ids] += allow.sum(1)
            live[ids] = (lengths[ids] < h) & allow[:, -1]
        return out, scores, lengths, used
