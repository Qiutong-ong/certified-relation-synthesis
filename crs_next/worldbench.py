import csv
import time

import gymnasium as gym
import numpy as np

from .world import World


def angle(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def collect(name, seed, test, horizon=20, *, count=None, hold=4, gravity=None):
    env = gym.make(name) if gravity is None else gym.make(name, g=gravity)
    pend = name.startswith("Pendulum")
    disc = name.startswith("Cart")
    rng = np.random.default_rng(seed)

    def obs(x):
        x = x.astype(float)
        return np.array([np.arctan2(x[1], x[0]), x[2]]) if pend else x

    episodes = []
    for j in range(count if count is not None else 180 if test else 120):
        x = obs(env.reset(seed=int(rng.integers(2**31)))[0])
        ep = []
        for i in range(horizon if test else 50):
            if not test or i % hold == 0:
                a = (
                    int(rng.integers(2))
                    if disc
                    else rng.uniform(-1, 1) * (2 if pend else 1)
                )
            y, _, term, trunc, _ = env.step(a if disc else np.array([a]))
            y = obs(y)
            d = y - x
            if pend:
                d[0] = angle(d[0])
            ep.append((np.r_[x, a], d, y))
            x = y
            if term or trunc:
                break
        episodes.append(ep)
    env.close()
    return episodes


def run():
    with open("results/world.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "env",
                "seed",
                "method",
                "train_n",
                "fit_s",
                "horizon",
                "trajectories",
                "nrmse",
            ]
        )
        for name in ["CartPole-v1", "Pendulum-v1", "MountainCarContinuous-v0"]:
            horizon = 20 if name.startswith("Cart") else 100
            for seed in range(5):
                x, d, _ = map(
                    np.stack, zip(*(r for ep in collect(name, seed, False) for r in ep))
                )
                scale = np.std(x[:, :-1], 0)
                test = collect(name, seed + 300, True, horizon)
                for method in ["crs", "explicit", "sindy", "mlp"]:
                    start = time.perf_counter()
                    m = World(x, d, method)
                    fit = time.perf_counter() - start
                    pred = np.stack([ep[0][0][:-1] for ep in test])
                    for i in range(horizon):
                        active = np.array([len(ep) > i for ep in test])
                        a = np.array([ep[i][0][-1] for ep in test if len(ep) > i])
                        pred[active] = m.step(np.column_stack([pred[active], a]))
                        if name.startswith("Pendulum"):
                            pred[:, 0] = angle(pred[:, 0])
                        if i + 1 in (1, 5, 10, 20, 50, 100):
                            e = pred[active] - np.stack(
                                [ep[i][2] for ep in test if len(ep) > i]
                            )
                            if name.startswith("Pendulum"):
                                e[:, 0] = angle(e[:, 0])
                            score = np.sqrt(np.mean((e / scale) ** 2))
                            w.writerow(
                                [name, seed, method, len(x), fit, i + 1, len(a), score]
                            )
                    print(name, seed, method, len(a), score, flush=True)
                    f.flush()


if __name__ == "__main__":
    run()
