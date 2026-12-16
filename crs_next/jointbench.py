"""Compare risk and risk-plus-budget on the same CPU kernel."""

import csv
from time import perf_counter

import numpy as np

from .horizon import Horizon, Planner
from .horizonbench import generate, names
from .trajectory import wrap


def run(loader=None):
    with open("results/joint.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "env",
                "seed",
                "noise",
                "policy",
                "issued",
                "safe",
                "breaches",
                "abstain",
                "work",
                "calls",
                "seconds",
            ]
        )
        for seed in range(71, 76):
            for i, name in enumerate(names):
                model, scale, states, batches = (
                    loader(i, seed) if loader else generate(name, seed)
                )
                engine = Horizon(model, states)
                p = Planner(engine, native=True)
                for noise in ["mixed", "fixed"]:
                    for j, (s, a, eps, r) in enumerate(batches[1:]):
                        obs = wrap(
                            s[:, :9] + eps * (r if noise == "mixed" else 0.05),
                            model.angles,
                        )
                        origin = engine.estimate(obs, a[:, :8])
                        u = a[:, 8:]
                        truth = s[:, 9:]
                        if j == 0:
                            gate = p.calibrate(origin, u, truth, tolerance=0.15)
                    b, h = u.shape
                    times = []
                    for _ in range(3):
                        start = perf_counter()
                        ref = model.rollout(origin.state, u)
                        times.append(perf_counter() - start)
                    errors = np.sqrt(
                        np.mean((wrap(ref - truth, model.angles) / scale) ** 2, axis=2)
                    )
                    first = np.where(errors > 0.15, np.arange(h), h).min(1)
                    for policy in ["plain", "gate", "joint"]:
                        if policy == "plain":
                            lengths = np.full(b, h)
                            work = b * h
                            calls = work
                        else:
                            times = []
                            for _ in range(3):
                                start = perf_counter()
                                y, _, lengths, work = p.predict(
                                    origin,
                                    u,
                                    gate=gate,
                                    budget=None if policy == "gate" else b * h // 2,
                                    block=max(1, h // 20),
                                )
                                times.append(perf_counter() - start)
                            calls = work * (2 * len(scale) + 1)
                            if policy == "gate":
                                cap = lengths.copy()
                            else:
                                assert work <= b * h // 2
                                assert np.all(lengths <= cap)
                            mask = np.arange(h) < lengths[:, None]
                            np.testing.assert_allclose(y[mask], ref[mask], atol=1e-6)
                        w.writerow(
                            [
                                name,
                                seed,
                                noise,
                                policy,
                                lengths.sum(),
                                np.minimum(lengths, first).sum(),
                                (lengths > first).sum(),
                                (lengths == 0).sum(),
                                work,
                                calls,
                                np.median(times),
                            ]
                        )
                    f.flush()
                print(name, seed, flush=True)


if __name__ == "__main__":
    run()
