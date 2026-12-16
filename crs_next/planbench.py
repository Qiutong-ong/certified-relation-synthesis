import csv
from contextlib import ExitStack
from time import perf_counter

import numpy as np
from lightgbm import LGBMRegressor

from .horizon import Horizon, Planner, PrefixGate, risk_curve
from .horizonbench import generate, names
from .trajectory import wrap


def run(loader=None):
    with ExitStack() as stack:

        def writer(name, fields):
            f = stack.enter_context(open("results/" + name + ".csv", "w"))
            w = csv.writer(f)
            w.writerow(("env seed noise " + fields).split())
            return w

        gates = writer(
            "gates",
            "tolerance method horizon issued safe breaches zero count used seconds",
        )
        cost = writer(
            "allocation",
            "fraction method horizon issued safe breaches zero count used seconds",
        )
        timing = writer(
            "runtime",
            "build_s python_s native_s full_s max_abs old_s new_s old_path new_path",
        )
        detail = writer(
            "decisions", "tolerance id safe_available clock spread risk lgbm"
        )
        for seed in range(71, 76):
            for idx, name in enumerate(names):
                data = loader(idx, seed) if loader else generate(name, seed)
                model, scale, states, batches = data
                e = Horizon(model, states)
                start = perf_counter()
                planner = Planner(e, native=True)
                build = perf_counter() - start
                for policy in ["mixed", "fixed"]:
                    key = [name, seed, policy]

                    def errors(y, target, model=model, scale=scale):
                        return np.sqrt(
                            np.mean(
                                (wrap(y - target, model.angles) / scale) ** 2, axis=-1
                            )
                        )

                    records = []
                    for j, (s, a, eps, rate) in enumerate(batches):
                        obs = wrap(
                            s[:, :9] + eps * (rate if policy == "mixed" else 0.05),
                            model.angles,
                        )
                        u = a[:, 8:]
                        target = s[:, 9:]
                        b, h = u.shape
                        tic = perf_counter()
                        origin = e.estimate(obs, a[:, :8])
                        setup = perf_counter() - tic
                        cloud = e._start(origin)
                        tic = perf_counter()
                        _, v = planner.chunk(cloud, u)
                        native = perf_counter() - tic
                        y = v[:, :, :-2]
                        aux = v[:, :, -2:]
                        loss = errors(y, target)
                        if j == 2:
                            tic = perf_counter()
                            _, py = Planner(e).chunk(cloud, u)
                            elapsed = perf_counter() - tic
                            tic = perf_counter()
                            prev = model.condition(obs, a[:, :8], scale)
                            old = perf_counter() - tic
                            old_loss = errors(model.rollout(prev, u), target)
                            times = []
                            for _ in range(5):
                                tic = perf_counter()
                                planner.predict(origin, u)
                                times.append(perf_counter() - tic)
                            timing.writerow(
                                [
                                    *key,
                                    build,
                                    elapsed,
                                    native,
                                    np.median(times),
                                    np.max(abs(py - v)),
                                    old,
                                    setup,
                                    np.sqrt(np.mean(old_loss**2)),
                                    np.sqrt(np.mean(loss**2)),
                                ]
                            )
                        age = np.broadcast_to(np.arange(1, h + 1), (b, h))
                        scores = {
                            "clock": age / h,
                            "spread": aux[:, :, 0],
                            "risk": risk_curve(aux, origin.noise, age),
                        }
                        feats = np.concatenate(
                            [
                                age[:, :, None] / h,
                                aux,
                                np.maximum.accumulate(aux, axis=1),
                                abs(y / scale),
                                scores["risk"][:, :, None],
                                np.broadcast_to(origin.noise[:, None, None], (b, h, 1)),
                            ],
                            axis=2,
                        )
                        records.append((scores, feats.reshape(b * h, -1), loss))
                    reg = LGBMRegressor(
                        n_estimators=80,
                        num_leaves=15,
                        learning_rate=0.07,
                        verbosity=-1,
                        n_jobs=1,
                        random_state=seed,
                    )
                    reg.fit(
                        records[0][1],
                        np.log(
                            0.001 + np.maximum.accumulate(records[0][2], axis=1)
                        ).ravel(),
                    )
                    for sc, features, _ in records[1:]:
                        sc["lgbm"] = np.exp(
                            reg.booster_.predict(features, num_threads=1)
                        ).reshape(b, h)
                    cal, _, ce = records[1]
                    test, _, loss = records[2]

                    def outcomes(lens, available):
                        return [
                            lens.sum(),
                            np.minimum(lens, available).sum(),
                            (lens > available).sum(),
                            (lens == 0).sum(),
                            len(lens),
                        ]

                    for tol in [0.05, 0.15]:
                        first = np.where(loss > tol, np.arange(h), h).min(1)
                        lengths = []
                        for method in ["clock", "spread", "risk", "lgbm"]:
                            gate = PrefixGate.fit(cal[method], ce, tolerance=tol)
                            lens = gate.lengths(test[method])
                            lengths.append(lens)
                            work = b * h
                            seconds = None
                            if method == "risk":
                                times = []
                                for _ in range(5):
                                    tic = perf_counter()
                                    stopped, _, online, work = planner.predict(
                                        origin, u, gate=gate
                                    )
                                    times.append(perf_counter() - tic)
                                seconds = np.median(times)
                                mask = np.arange(h) < online[:, None]
                                assert np.isnan(stopped[~mask]).all()
                                np.testing.assert_allclose(
                                    stopped[mask], y[mask], atol=1.0e-9
                                )
                                np.testing.assert_array_equal(online, lens)
                            gates.writerow(
                                [
                                    *key,
                                    tol,
                                    method,
                                    h,
                                    *outcomes(lens, first),
                                    work,
                                    seconds,
                                ]
                            )
                        for i in range(b):
                            detail.writerow(
                                [*key, tol, i, first[i], *[l[i] for l in lengths]]
                            )
                    for frac in [0.5, 0.75]:
                        for method in ("equal", "spread", "risk"):
                            times = []
                            for _ in range(3):
                                tic = perf_counter()
                                pred, _, lens, work = planner.predict(
                                    origin,
                                    u,
                                    mode=method,
                                    budget=int(frac * b * h),
                                    block=max(1, h // 20),
                                )
                                times.append(perf_counter() - tic)
                            assert work == lens.sum() == int(frac * b * h)
                            mask = np.arange(h) < lens[:, None]
                            np.testing.assert_allclose(pred[mask], y[mask], atol=1.0e-8)
                            for_tol = np.where(loss > 0.15, np.arange(h), h).min(1)
                            cost.writerow(
                                [
                                    *key,
                                    frac,
                                    method,
                                    h,
                                    *outcomes(lens, for_tol),
                                    work,
                                    np.median(times),
                                ]
                            )
                    print(*key, flush=True)


if __name__ == "__main__":
    run()
