"""Independent training, ranking, calibration and final testing on action replay."""

import csv
from time import perf_counter

import numpy as np
from lightgbm import LGBMRegressor

from .horizon import Horizon, PrefixGate
from .noisebench import Trajectory, collect, corrupt, flatten, names, pack
from .trajectory import wrap


def generate(name, seed, count=300):
    angles = (0,) if name.startswith("P") else ()
    H = 10 if name.startswith("Cart") else 160
    episodes = pack(collect(name, seed, False))
    original = flatten(episodes, angles)[0][:, :-1].std(0)
    noisy = corrupt(episodes, original, 0.05, False, seed + 2000, angles)
    model = Trajectory(noisy, angles)
    states = flatten(noisy, angles)[0][:, :-1]
    scale = states.std(0)

    def batch(j):
        paths = []
        block = 0
        while len(paths) < count:
            data = pack(
                collect(
                    name,
                    seed + 10000 * j + block * 100,
                    True,
                    H + 8,
                    count=count,
                    hold=4,
                )
            )
            paths.extend((s, u) for s, u in data if len(u) == H + 8)
            block += 1
        s, u = map(np.stack, zip(*paths[:count]))
        rng = np.random.default_rng(seed + 30000 + j * 500)
        eps = rng.normal(size=s[:, :9].shape) * original
        rate = rng.choice([0.01, 0.05, 0.12], size=(len(s), 1, 1))
        return s, u, eps, rate

    return model, scale, states, [batch(j) for j in [1, 2, 3]]


def evaluate(data, seed, name, policy, settings, writers):
    m, scale, states, batches = data
    engine = Horizon(m, states)
    tol = 0.15
    alpha = 0.1

    def setup(data):
        s, u, eps, r = data
        noisy = wrap(s[:, :9] + eps * (r if policy == "mixed" else 0.05), m.angles)
        tic = perf_counter()
        origin = engine.estimate(noisy, u[:, :8])
        setup_s = perf_counter() - tic
        return noisy, u[:, :8], origin, u[:, 8:], s[:, 9:], setup_s, s[:, 8]

    def error(y, target):
        return np.sqrt(np.mean((wrap(y - target, m.angles) / scale) ** 2, axis=-1))

    def stats(e, lengths):
        valid = np.arange(e.shape[1]) < lengths[:, None]
        bad = (e > tol) & valid
        good = valid & ~np.maximum.accumulate(bad, axis=1)
        return [
            lengths.sum(),
            good.sum(),
            bad.any(1).sum(),
            (lengths == 0).sum(),
            len(e),
        ]

    def full(batch):
        obs, a, o, u, target, setup_s, initial = setup(batch)
        y, aux, _ = engine.forecast(o, u)
        e = error(y, target)
        h = e.shape[1]
        clock = np.broadcast_to(np.arange(1, h + 1) / h, e.shape)
        spread = aux[:, :, 0]
        score = aux[:, :, 2]
        features = np.concatenate(
            [
                clock[:, :, None],
                aux,
                np.maximum.accumulate(aux, axis=1),
                abs(y / scale),
                np.broadcast_to(o.noise[:, None, None], e.shape + (1,)),
            ],
            axis=2,
        )
        return (
            {"clock": clock, "spread": spread, "adaptive": score},
            features,
            e,
            (obs, a, o, u, target, setup_s, initial),
        )

    _score0, X, loss, _ = full(batches[0])
    reg = LGBMRegressor(
        n_estimators=80,
        num_leaves=15,
        learning_rate=0.07,
        verbosity=-1,
        n_jobs=1,
        random_state=seed,
    )

    def matrix(x):
        return x.reshape(-1, x.shape[-1])

    reg.fit(matrix(X), np.log(0.001 + np.maximum.accumulate(loss, axis=1)).ravel())

    def scored(batch):
        scores, x, e, info = full(batch)
        scores["lgbm"] = np.exp(reg.booster_.predict(matrix(x), num_threads=1)).reshape(
            e.shape
        )
        return scores, e, info

    calib, ce, _ = scored(batches[1])
    test, e, info = scored(batches[2])
    obs, a, o, u, target, setup_s, initial = info
    b, h = u.shape
    key = [name, seed, policy]
    for method in test:
        gate = PrefixGate.fit(calib[method], ce, tolerance=tol, alpha=alpha)
        length = gate.lengths(test[method])
        writers[0].writerow([*key, method, h, gate.threshold, *stats(e, length)])
        for j in range(b):
            fail = np.flatnonzero(e[j] > tol)
            writers[3].writerow(
                [*key, method, j, int(length[j]), int(fail[0]) if len(fail) else h]
            )
    tic = perf_counter()
    previous = m.condition(obs, a, scale)
    old_s = perf_counter() - tic
    for method, x, latency in [
        ("last", obs[:, -1], 0.0),
        ("dev2", previous, old_s),
        ("dev3", o.state, setup_s),
    ]:
        err = error(m.rollout(x, u), target)
        writers[2].writerow(
            [
                *key,
                method,
                latency,
                np.sqrt(np.mean(error(x, initial) ** 2)),
                np.sqrt(np.mean(err**2)),
                np.sqrt(np.mean(err[:, -1] ** 2)),
            ]
        )
    for fraction in settings:
        budget = int(fraction * b * h)
        for method in ["equal", "spread", "adaptive"]:
            tic = perf_counter()
            y, _, length = engine.forecast(
                o, u, budget=budget, mode=method, block=max(1, h // 20)
            )
            elapsed = perf_counter() - tic
            err = error(y, target)
            np.testing.assert_allclose(
                err[np.isfinite(err)], e[np.isfinite(err)], atol=1e-10
            )
            assert length.sum() == budget
            writers[1].writerow(
                [*key, method, h, fraction, elapsed, *stats(err, length)]
            )


def run(loader=None):
    import contextlib

    with contextlib.ExitStack() as stack:
        writers = []
        for fname, fields in [
            ("horizon", "horizon cutoff issued safe breaches abstain count"),
            ("budget", "horizon fraction seconds issued safe breaches abstain count"),
            ("estimate", "seconds start_rmse path_rmse end_rmse"),
            ("prefix", "id issued safe_available"),
        ]:
            file = stack.enter_context(open(f"results/pilot/{fname}.csv", "w"))
            writer = csv.writer(file)
            writer.writerow(("env seed noise method " + fields).split())
            writers.append(writer)
        for seed in range(61, 66):
            for i, name in enumerate(names):
                data = loader(i, seed) if loader else generate(name, seed)
                for policy in ["mixed", "fixed"]:
                    evaluate(data, seed, name, policy, [0.5, 0.75], writers)
                    print(name, seed, policy, flush=True)


if __name__ == "__main__":
    run()
