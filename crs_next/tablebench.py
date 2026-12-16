import csv
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor

from crs_v05 import solve
from crs_v05.evaluate import industrial

from .robust import repair, robust_solve


def run():
    with open("results/labels.csv", "w") as f:
        out = csv.writer(f)
        out.writerow(["table", "seed", "noise", "method", "nrmse", "mae"])
        for name, seed, ((x, y), (v, t), (test, z)) in industrial(
            Path("../uci05"), range(91, 96)
        ):
            seed = int(seed)
            rng = np.random.default_rng(seed + 200)
            label_scale = y.std()
            for kind in ["clean", "gaussian", "spikes"]:

                def corrupt(a, kind=kind, rng=rng, scale=label_scale):
                    if kind == "clean":
                        return a.copy()
                    noise = rng.normal(size=len(a)) * scale
                    if kind == "gaussian":
                        return a + 0.1 * noise
                    return a + 2 * noise * (rng.random(len(a)) < 0.1)

                target, valid = corrupt(y), corrupt(t)
                for method in [
                    "stable",
                    "robust",
                    "extra",
                    "lgbm",
                    "lgbm_l1",
                    "repair_lgbm",
                ]:
                    if method == "stable":
                        pred = solve(x, target, v, valid, mode="stable").predict(test)
                    elif method == "robust":
                        pred = robust_solve(x, target, v, valid).predict(test)
                    elif method == "extra":
                        pred = (
                            ExtraTreesRegressor(
                                n_estimators=150, n_jobs=1, random_state=seed
                            )
                            .fit(x, target)
                            .predict(test)
                        )
                    else:
                        a = repair(x, target)[0] if method == "repair_lgbm" else target
                        reg = LGBMRegressor(
                            n_estimators=200,
                            num_leaves=24,
                            learning_rate=0.05,
                            objective="mae" if method == "lgbm_l1" else "regression",
                            random_state=seed,
                            n_jobs=1,
                            verbosity=-1,
                        )
                        pred = reg.fit(x, a).booster_.predict(test, num_threads=1)
                    out.writerow(
                        [
                            name,
                            seed,
                            kind,
                            method,
                            np.sqrt(np.mean((z - pred) ** 2)) / z.std(),
                            np.mean(abs(z - pred)),
                        ]
                    )
                f.flush()
            print(name, seed, flush=True)


if __name__ == "__main__":
    run()
