"""Engineering-unit API, including marginal intervals for each channel and lead."""

import numpy as np

from .wide import PeriodicWide, Wide, _clean
from .relation import LeadRelationWide


class PanelForecast:
    def __init__(self, period=24, neighbors=6, *, weekly=False, relation_gate=False):
        if relation_gate and not weekly:
            raise ValueError("relation_gate requires weekly=True")
        self.weekly = weekly
        self.core = (LeadRelationWide if relation_gate else PeriodicWide if weekly else Wide)(period, neighbors)
        self.radius = None

    def fit(self, train, validation, mask=None):
        train = _clean(train)
        if (
            train.ndim != 2
            or np.ndim(validation) != 2
            or np.shape(validation)[1] != train.shape[1]
        ):
            raise ValueError("expected matching panel shapes")
        self.mean = train.mean(0, dtype=float).astype("f")
        self.scale = train.std(0, dtype=float).astype("f")
        if np.any(self.scale <= 0):
            raise ValueError("remove constant training channels")
        self.radius = None
        self.core.fit(
            (train - self.mean) / self.scale,
            (_clean(validation) - self.mean) / self.scale,
            mask,
        )
        return self

    def forecast(self, history, horizon=96, *, block=96, origins=None):
        x = _clean(history)
        if x.ndim != 3 or x.shape[1:] != (336, len(self.mean)):
            raise ValueError("history shape mismatch")
        x = (x - self.mean) / self.scale
        if self.weekly:
            return (
                self.core.rollout(x, origins, horizon, block=block) * self.scale
                + self.mean
            )
        return self.core.rollout(x, horizon, block=block) * self.scale + self.mean

    def calibrate(self, history, observations, mask=None, *, alpha=0.1, origins=None):
        if self.radius is not None or not 0 < alpha < 1:
            raise ValueError("invalid or repeated calibration")
        y = np.asarray(observations, dtype=np.float32)
        if y.ndim != 3 or not 1 <= y.shape[1] <= Wide.horizon:
            raise ValueError("expected B x H x D")
        valid = np.ones_like(y, bool) if mask is None else np.asarray(mask, bool)
        if valid.shape != y.shape or not np.isfinite(y[valid]).all():
            raise ValueError("invalid observed targets or mask")
        y = np.where(valid, y, 0.0)
        h = y.shape[1]
        z = _clean(history)
        if (
            z.shape != (len(y), 336, len(self.mean))
            or not len(y)
            or y.shape[2] != len(self.mean)
        ):
            raise ValueError("calibration shape mismatch")
        if self.weekly and np.shape(origins) != (len(y),):
            raise ValueError("supply calibration origins")
        residual = np.empty_like(y)
        for i in range(0, len(z), 4):
            residual[i : i + 4] = abs(
                self.forecast(
                    z[i : i + 4], h, origins=origins[i : i + 4] if self.weekly else None
                )
                - y[i : i + 4]
            )
        residual[~valid] = np.inf
        count = np.isfinite(residual).sum(0)
        rank = np.ceil((count + 1) * (1 - alpha)).astype(int) - 1
        ordered = np.sort(residual, axis=0)
        val = np.take_along_axis(ordered, np.minimum(rank, len(y) - 1)[None], axis=0)[0]
        self.radius = np.where(rank < count, val, np.inf)
        return self

    def interval(self, history, *, origins=None):
        if self.radius is None:
            raise RuntimeError("calibrate on separate past targets first")
        y = self.forecast(history, len(self.radius), origins=origins)
        return y - self.radius, y, y + self.radius


class CoverageTracker:
    """Adjust widths after complete, non-overlapping batches have matured."""

    def __init__(self, radius, scale, alpha=0.1):
        self.radius = np.asarray(radius, float).copy()
        self.floor = np.asarray(scale, float) * 0.005
        if (
            self.radius.ndim != 2
            or not self.radius.size
            or self.floor.shape != (self.radius.shape[1],)
            or not np.isfinite(self.floor).all()
            or np.any(self.floor <= 0)
            or np.isnan(self.radius).any()
            or np.any(self.radius < 0)
            or not 0 < alpha < 1
        ):
            raise ValueError("invalid calibration")
        self.alpha = alpha
        self.logwidth = np.zeros(self.radius.shape[1])
        self.next_time = None

    def bounds(self, point):
        y = _clean(point)
        if y.shape != self.radius.shape:
            raise ValueError("one whole forecast is required")
        r = np.maximum(self.radius, self.floor) * np.exp(self.logwidth)
        return y - r, y + r

    def update(self, start, point, observed, mask=None):
        if not isinstance(start, (int, np.integer)) or (
            self.next_time is not None and start < self.next_time
        ):
            raise ValueError("overlap or stale feedback")
        lo, hi = self.bounds(point)
        truth = np.asarray(observed, dtype=float)
        valid = np.ones_like(truth, bool) if mask is None else np.asarray(mask, bool)
        if valid.shape != lo.shape or truth.shape != lo.shape or not np.isfinite(truth[valid]).all():
            raise ValueError("mismatched outcome")
        self.next_time = int(start) + len(truth)
        if not valid.any():
            return
        miss = valid & ((truth < lo) | (truth > hi))
        count = valid.sum(0)
        global_gap = miss.sum() / valid.sum() - self.alpha
        local = (miss.sum(0) - self.alpha * count) / (count + 3.0)
        adjustment = 0.6 * local + 0.25 * global_gap
        self.logwidth = np.clip(
            self.logwidth + np.where(count > 0, adjustment, 0.0), -1.5, 2.5
        )
