"""Head-to-head trial with shared path predictions and independent calibration."""

import csv
from time import perf_counter

import numpy as np
from lightgbm import LGBMRegressor

from .frontier import Replay, frontier
from .horizon import Horizon, PrefixGate
from .horizonbench import generate, names
from .trajectory import wrap


def simulate(ref, batch, policy):
    s, a, eps, r = batch
    obs = wrap(s[:, :9] + eps * (r if policy == "mixed" else 0.05), ref.engine.angles)
    path = ref.predict(obs, a[:, :8], a[:, 8:])
    loss = np.sqrt(
        np.mean(
            (wrap(path.mean - s[:, 9:], ref.engine.angles) / ref.engine.scale) ** 2,
            axis=2,
        )
    )
    return path, loss


def compare(ref, batches, seed, policy):
    train, cal, test = [simulate(ref, b, policy) for b in batches]

    def learned(feats, cut):
        x, cv, te = [f.reshape(-1, f.shape[-1]) for f in feats]
        h = train[1].shape[1]
        target = np.log(0.001 + np.maximum.accumulate(train[1], axis=1))
        clf = LGBMRegressor(
            n_estimators=80,
            num_leaves=15,
            learning_rate=0.07,
            verbosity=-1,
            n_jobs=1,
            random_state=seed,
        )
        clf.fit(x[cut * h :], target[cut:].ravel())
        return [clf.booster_.predict(a, num_threads=1).reshape(-1, h) for a in (cv, te)]

    basic = [p.features for p, _ in [train, cal, test]]
    old = learned(basic, 0)
    for tol in [0.05, 0.15]:
        start = perf_counter()
        probabilities = [p.probability(tol) for p, _ in [train, cal, test]]
        curves = [frontier(p) for p in probabilities]
        elapsed = perf_counter() - start
        extra = [
            np.concatenate(
                [
                    x,
                    np.stack(
                        [
                            p.peaks.mean(axis=1),
                            p.peaks.std(axis=1),
                            p.peaks.max(axis=1),
                            prob,
                            curve,
                        ],
                        axis=2,
                    ),
                ],
                axis=2,
            )
            for x, (p, _), prob, curve in zip(
                basic, [train, cal, test], probabilities, curves
            )
        ]
        enhanced = learned(extra, 90)
        methods = {
            "dev3": [f[:, :, -2] for f in basic[1:]],
            "lgbm": old,
            "lgbm_plus": enhanced,
            "replay": probabilities[1:],
            "frontier": curves[1:],
        }
        for method, (score, held) in methods.items():
            gate = PrefixGate.fit(score, cal[1], tolerance=tol, alpha=0.10)
            lengths = gate.lengths(held)
            first = np.where(test[1] > tol, np.arange(gate.horizon), gate.horizon).min(
                axis=1
            )
            yield tol, method, gate, lengths, first, elapsed


def run(loader=None, seeds=range(101, 111), prefix="results/"):
    with (
        open(prefix + "frontier.csv", "w") as f,
        open(prefix + "frontier_paths.csv", "w") as g,
    ):
        w = csv.writer(f)
        d = csv.writer(g)
        w.writerow(
            [
                "env",
                "seed",
                "noise",
                "tolerance",
                "method",
                "horizon",
                "count",
                "issued",
                "safe",
                "breach",
                "zero",
                "cutoff",
            ]
        )
        d.writerow(
            [
                "env",
                "seed",
                "noise",
                "tolerance",
                "id",
                "intact",
                "dev3",
                "lgbm",
                "lgbm_plus",
                "replay",
                "frontier",
            ]
        )
        for seed in seeds:
            for i, name in enumerate(names):
                model, _, states, batches = (
                    loader(i, seed) if loader else generate(name, seed)
                )
                s, u, _, _ = batches[0]
                ref = Replay(Horizon(model, states), s[:90], u[:90])
                for noise in ["mixed", "fixed"]:
                    cols = []
                    for tol, method, gate, l, first, _ in compare(
                        ref, batches, seed, noise
                    ):
                        w.writerow(
                            [
                                name,
                                seed,
                                noise,
                                tol,
                                method,
                                gate.horizon,
                                len(l),
                                l.sum(),
                                np.minimum(l, first).sum(),
                                (l > first).sum(),
                                (l == 0).sum(),
                                gate.threshold,
                            ]
                        )
                        cols.append(l)
                        if method == "frontier":
                            for j in range(len(first)):
                                d.writerow(
                                    [
                                        name,
                                        seed,
                                        noise,
                                        tol,
                                        j,
                                        first[j],
                                        *[v[j] for v in cols],
                                    ]
                                )
                            cols = []
                    f.flush()
                    g.flush()
                print(name, seed, flush=True)


if __name__ == "__main__":
    run()
