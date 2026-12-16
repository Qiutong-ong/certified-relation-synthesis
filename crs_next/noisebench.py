import csv
import time

import numpy as np
from pysindy import STLSQ
from sklearn.linear_model import Ridge

from .trajectory import Trajectory, basis, collapse, flatten, windows, wrap
from .world import World, design
from .worldbench import collect

names = ["CartPole-v1", "Pendulum-v1", "MountainCarContinuous-v0"]


def pack(episodes):
    return [
        (
            np.vstack([ep[0][0][:-1], *[r[2] for r in ep]]),
            np.array([r[0][-1] for r in ep]),
        )
        for ep in episodes
    ]


def corrupt(episodes, scale, rate, spike, seed, angles):
    rng = np.random.default_rng(seed)
    out = []
    for s, u in episodes:
        eps = rng.normal(size=s.shape) * rate
        if spike:
            eps += rng.normal(size=s.shape) * 0.5 * (rng.random(s.shape) < 0.02)
        out.append((wrap(s + scale * eps, angles), u))
    return out


class External:
    def __init__(self, x, d, kind, strength, blocks=None):
        self.nodes = basis(x.shape[1])
        phi = design(x, self.nodes)
        self.lo, self.hi = WorldBounds(x, d)
        if blocks is not None:
            phi = collapse(phi, blocks)
            d = collapse(d, blocks)
        self.norm = np.maximum(np.linalg.norm(phi, axis=0), 1e-9)
        self.model = (
            Ridge(alpha=strength, fit_intercept=False)
            if kind == "ridge"
            else STLSQ(threshold=strength, alpha=1e-7, normalize_columns=False)
        )
        self.model.fit(phi / self.norm, d)

    def step(self, x):
        return np.clip(
            x[:, :-1] + self.model.predict(design(x, self.nodes) / self.norm),
            self.lo,
            self.hi,
        )


def WorldBounds(x, d):
    end = x[:, :-1] + d
    lo, hi = end.min(0), end.max(0)
    lo[(end == lo).sum(0) < 5] = -np.inf
    hi[(end == hi).sum(0) < 5] = np.inf
    return lo, hi


def measure(m, test, scale, angles, h, offset):
    pred = np.stack([s[0] for s, u in test]) + offset
    dead = np.zeros(len(pred), bool)
    history = []
    rows = []
    for i in range(h):
        active = np.array([i < len(u) for s, u in test])
        truth = np.stack([s[i + 1] for s, u in test if i < len(u)])
        a = np.array([u[i] for s, u in test if i < len(u)])
        with np.errstate(all="ignore"):
            y = wrap(m.step(np.column_stack([pred[active], a])), angles)
            e = wrap(y - truth, angles) / scale
            bad = (~np.isfinite(e).all(1)) | (np.max(abs(e), 1) > 100)
            dead[active] |= bad
            pred[active] = np.where(dead[active, None], 0.0, y)
            loss = np.where(
                dead[active], 100.0, np.minimum(100.0, np.mean(e**2, axis=1))
            )
        history.append(loss)
        if i + 1 in (1, 5, 10, 20, 50, 100, 200, h):
            rows.append(
                [
                    i + 1,
                    len(a),
                    np.sqrt(loss.mean()),
                    np.sqrt(np.concatenate(history).mean()),
                    dead[active].mean(),
                    (loss >= 100).mean(),
                ]
            )
    return rows


def choose(train, angles, method, integral=False):
    cut = int(0.8 * len(train))
    x, d = flatten(train[:cut], angles)
    val = train[cut:]
    scale = x[:, :-1].std(0)
    opts = [
        External(x, d, method, v)
        for v in (
            [1e-7, 0.0001, 0.01, 0.1] if method == "ridge" else [1e-5, 0.001, 0.01, 0.1]
        )
    ]
    if method == "sindy":
        opts.append(World(x, d, "sindy"))
    if integral:
        blocks = list(windows([len(u) for s, u in train[:cut]]))
        opts.extend(
            External(x, d, method, v, blocks)
            for v in (
                [1e-7, 0.0001, 0.01, 0.1]
                if method == "ridge"
                else [1e-5, 0.001, 0.01, 0.1]
            )
        )

    def score(m):
        return measure(m, val, scale, angles, 10, 0.0)[-1][3]

    return min(opts, key=score)


def run(seeds=range(31, 36), output="results/noise.csv", integral=False):
    with open(output, "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "env",
                "seed",
                "train",
                "init",
                "method",
                "fit_s",
                "horizon",
                "n",
                "endpoint",
                "path",
                "failed",
                "capped",
            ]
        )
        for name in names:
            ang = (0,) if name.startswith("P") else ()
            h = 20 if name.startswith("Cart") else 200
            for seed in seeds:
                tr = pack(collect(name, seed, False))
                test = pack(collect(name, seed + 800, True, h))
                scale = flatten(tr, ang)[0][:, :-1].std(0)
                init = (
                    np.random.default_rng(6000 + seed).normal(
                        size=(len(test), len(scale))
                    )
                    * scale
                )
                for label, rate, spike in [
                    ("clean", 0, 0),
                    ("g1", 0.01, 0),
                    ("g5", 0.05, 0),
                    ("spikes", 0.02, 1),
                ]:
                    data = corrupt(tr, scale, rate, spike, 5000 + seed, ang)
                    for method in (
                        ["sindy", "ridge"]
                        if integral
                        else ["trajectory", "window", "dev1", "sindy", "ridge"]
                    ):
                        start = time.perf_counter()
                        if method in ("trajectory", "window"):
                            model = Trajectory(data, ang, refine=method == "trajectory")
                        elif method == "dev1":
                            model = World(*flatten(data, ang))
                        else:
                            model = choose(data, ang, method, integral)
                        t = time.perf_counter() - start
                        for noise in [0, 0.01]:
                            for row in measure(
                                model, test, scale, ang, h, noise * init
                            ):
                                writer.writerow(
                                    [name, seed, label, noise, method, t, *row]
                                )
                        f.flush()
                    print(name, seed, label, flush=True)


if __name__ == "__main__":
    run()
    run(output="results/integral.csv", integral=True)
