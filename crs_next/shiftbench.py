"""Stress a frozen stopping rule under changed pendulum gravity."""

import csv
from time import perf_counter

import numpy as np

from .frontier import FrontierPlanner, Replay
from .horizon import Horizon, PrefixGate
from .horizonbench import collect, generate, names, pack
from .trajectory import wrap


def run(loader=None):
    with (
        open("results/gravity.csv", "w") as f,
        open("results/replay_cpu.csv", "w") as g,
    ):
        w = csv.writer(f)
        z = csv.writer(g)
        w.writerow(
            [
                "seed",
                "gravity",
                "calibration",
                "alpha",
                "issued",
                "intact",
                "breaches",
                "zero",
                "count",
            ]
        )
        z.writerow(
            [
                "env",
                "seed",
                "compile_s",
                "python_s",
                "native_s",
                "max_delta",
                "length_disagreement",
            ]
        )
        for seed in range(101, 106):
            for i, name in enumerate(names):
                model, scale, states, batches = (
                    loader(i, seed) if loader else generate(name, seed)
                )
                s, u, _, _ = batches[0]
                e = Horizon(model, states)
                replay = Replay(e, s[:90], u[:90])
                base = FrontierPlanner(replay)
                tic = perf_counter()
                fast = FrontierPlanner(replay, native=True)
                build = perf_counter() - tic

                def inputs(batch, model=model):
                    s, u, eps, r = batch
                    return (
                        wrap(s[:, :9] + eps * r, model.angles),
                        u[:, :8],
                        u[:, 8:],
                        s[:, 9:],
                    )

                cal = inputs(batches[1])
                test = inputs(batches[2])
                gate = fast.calibrate(*cal)
                values = []
                costs = []
                for planner in (base, fast):
                    times = []
                    for _ in range(3):
                        tic = perf_counter()
                        y, score = planner.score(*test[:3], 0.15)
                        times.append(perf_counter() - tic)
                    values.append((y, gate.lengths(score)))
                    costs.append(np.median(times))
                delta = np.max(np.abs(values[0][0] - values[1][0]))
                disagreements = (values[0][1] != values[1][1]).sum()
                z.writerow([name, seed, build, *costs, delta, disagreements])
                g.flush()
                if i != 1:
                    continue

                def sample(part, gravity, seed=seed, name=name, scale=scale):
                    rng = np.random.default_rng(seed + part * 9000)
                    data = pack(
                        collect(
                            name,
                            seed + part * 7000,
                            True,
                            168,
                            count=300,
                            hold=4,
                            gravity=gravity,
                        )
                    )
                    s, u = map(np.stack, zip(*data))
                    noise = rng.normal(size=s[:, :9].shape) * scale
                    r = rng.choice([0.01, 0.05, 0.12], size=(len(s), 1, 1))
                    return inputs((s, u, noise, r))

                def measure(batch, fast=fast, scale=scale):
                    y, q = fast.score(*batch[:3], 0.15)
                    err = np.sqrt(
                        np.mean((wrap(y - batch[3], (0,)) / scale) ** 2, axis=2)
                    )
                    return q, err

                original = measure(cal)
                for gravity in [10.0, 10.5, 11.5]:
                    local = measure(sample(9, gravity))
                    scores, loss = measure(sample(10, gravity))
                    intact = np.where(loss > 0.15, np.arange(160), 160).min(1)
                    for label, values in [("original", original), ("local", local)]:
                        for alpha in [0.1, 0.075]:
                            gate = PrefixGate.fit(*values, tolerance=0.15, alpha=alpha)
                            lengths = gate.lengths(scores)
                            w.writerow(
                                [
                                    seed,
                                    gravity,
                                    label,
                                    alpha,
                                    lengths.sum(),
                                    np.minimum(lengths, intact).sum(),
                                    (lengths > intact).sum(),
                                    (lengths == 0).sum(),
                                    len(lengths),
                                ]
                            )
                    f.flush()
            print(seed, flush=True)


if __name__ == "__main__":
    run()
