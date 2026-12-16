"""Prefix selection with an explicit cost for first breaches."""

from dataclasses import dataclass

import numpy as np

from .horizon import PrefixGate, finite
from .trajectory import Trajectory, wrap


def frontier(prob):
    """Minimum first-breach cost per extra intact step on the achievable prefix frontier."""
    p = finite(prob)
    if (
        p.ndim != 2
        or not p.size
        or (p < 0).any()
        or (p > 1).any()
        or (np.diff(p, axis=1) < -1e-12).any()
    ):
        raise ValueError("need cumulative first-hit probabilities")
    b, _h = p.shape
    cost = np.diff(p, axis=1, prepend=0.0)
    gain = np.maximum(1 - p, 1e-10)
    # Store the endpoints of undominated extensions. Pool only extensions that
    # would be cheaper than their own prerequisites.
    out = np.empty_like(p)
    for i in range(b):
        stack = []
        for t, (dc, dg) in enumerate(zip(cost[i], gain[i])):
            while stack and stack[-1][1] * dg > dc * stack[-1][2]:
                _, c, g = stack.pop()
                dc += c
                dg += g
            stack.append((t, dc, dg))
        first = 0
        for end, c, g in stack:
            out[i, first : end + 1] = c / g
            first = end + 1
    return out


@dataclass(frozen=True)
class Paths:
    mean: np.ndarray
    peaks: np.ndarray
    features: np.ndarray

    def probability(self, tol):
        if not 0 < tol < np.inf:
            raise ValueError("invalid tolerance")
        ratio = self.peaks / tol
        return np.mean(1 / (1 + np.maximum(ratio, 1e-9) ** -5), axis=1)


class Replay:
    """Learn response from labeled pre-calibration episodes. Never refit at test time."""

    def __init__(self, engine, states, actions, *, pairs=8):
        self.engine = engine
        states, actions = finite(states), finite(actions)
        if (
            states.ndim != 3
            or states.shape[2] != len(engine.scale)
            or actions.shape != (len(states), states.shape[1] - 1)
            or type(pairs) != int
            or pairs < 1
        ):
            raise ValueError("invalid reference")
        self.reference = Trajectory(list(zip(states, actions)), engine.angles)
        self._initialize(engine, pairs)

    @classmethod
    def from_model(cls, engine, model, *, pairs=8):
        if (
            engine.model.width != model.width
            or engine.model.angles != model.angles
            or type(pairs) != int
            or pairs < 1
        ):
            raise ValueError("incompatible reference model")
        obj = cls.__new__(cls)
        obj.engine = engine
        obj.reference = model
        obj._initialize(engine, pairs)
        return obj

    def _initialize(self, engine, pairs):
        from copy import copy

        self.reference_engine = copy(engine)
        self.reference_engine.model = self.reference
        d = len(engine.scale)
        rng = np.random.default_rng(604)
        directions = rng.normal(size=(pairs, d))
        # Spread directions across all axes with paired signs and stratified lengths.
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        from scipy.stats import chi

        directions *= chi.ppf((np.arange(pairs) + 0.5) / pairs, d)[:, None]
        self.directions = np.concatenate([directions, -directions])

    def predict(self, obs, past, controls):
        from .horizon import risk_curve

        e = self.engine
        origin = e.estimate(obs, past)
        ref = self.reference_engine.estimate(obs, past)
        u = finite(controls)
        if u.ndim != 2 or not u.size or len(u) != len(obs):
            raise ValueError("invalid controls")
        mean, aux, _ = e.forecast(origin, u)
        rays = ref.state[:, None, :] + self.directions @ ref.directions
        b, n, d = rays.shape
        h = u.shape[1]
        peaks = np.empty((b, n, h))
        for t, a in enumerate(u.T):
            x = np.concatenate(
                [rays, np.broadcast_to(a[:, None, None], (b, n, 1))], axis=2
            )
            rays = self.reference.step(x.reshape(-1, d + 1)).reshape(b, n, d)
            err = wrap(rays - mean[:, None, t], e.angles) / e.scale
            peaks[:, :, t] = np.sqrt(np.mean(err**2, axis=2))
        np.maximum.accumulate(peaks, axis=2, out=peaks)
        age = np.broadcast_to(np.arange(1, h + 1), u.shape)
        features = np.concatenate(
            [
                age[:, :, None] / h,
                aux[:, :, :2],
                np.maximum.accumulate(aux[:, :, :2], axis=1),
                abs(mean / e.scale),
                risk_curve(aux, origin.noise, age)[:, :, None],
                np.broadcast_to(origin.noise[:, None, None], (b, h, 1)),
            ],
            axis=2,
        )
        return Paths(mean, finite(peaks), features)


class FrontierPlanner:
    """Calibrate once on independent episodes. All future actions must be known."""

    def __init__(self, replay, *, native=False):
        self.replay = replay
        self.kernel = None
        if native:
            from .nativefront import NativeFront

            self.kernel = NativeFront(replay)
        self._gate = None

    def score(self, obs, past, controls, tolerance):
        ref = self.replay
        if self.kernel:
            o = ref.engine.estimate(obs, past)
            q = ref.reference_engine.estimate(obs, past)
            rays = q.state[:, None, :] + ref.directions @ q.directions
            return self.kernel.run(
                o.state, rays, finite(controls), ref.engine.scale, tolerance
            )
        trace = ref.predict(obs, past, controls)
        return trace.mean, frontier(trace.probability(tolerance))

    def calibrate(self, obs, past, controls, truth, *, tolerance=0.15, alpha=0.1):
        if self._gate is not None:
            raise RuntimeError("threshold frozen")
        y, s = self.score(obs, past, controls, tolerance)
        truth = finite(truth)
        if truth.shape != y.shape:
            raise ValueError("truth must match rollout shape")
        e = self.replay.engine
        loss = np.sqrt(np.mean((wrap(y - truth, e.angles) / e.scale) ** 2, axis=-1))
        self._gate = PrefixGate.fit(s, loss, tolerance=tolerance, alpha=alpha)
        return self._gate

    def predict(self, obs, past, controls):
        if self._gate is None:
            raise RuntimeError("calibrate before issuing a prefix")
        y, s = self.score(obs, past, controls, self._gate.tolerance)
        lengths = self._gate.lengths(s)
        y[np.arange(y.shape[1]) >= lengths[:, None]] = np.nan
        return y, lengths
