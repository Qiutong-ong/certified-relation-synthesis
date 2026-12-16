import csv

import numpy as np

from .noisebench import Trajectory, collect, corrupt, flatten, measure, names, pack


def run():
    with open("results/history.csv", "w") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "env",
                "seed",
                "method",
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
            h = 10 if name.startswith("Cart") else 100
            for seed in range(41, 46):
                tr = pack(collect(name, seed, False))
                scale = flatten(tr, ang)[0][:, :-1].std(0)
                model = Trajectory(corrupt(tr, scale, 0.05, 0, seed + 700, ang), ang)
                observed_scale = flatten(
                    corrupt(tr, scale, 0.05, 0, seed + 700, ang), ang
                )[0][:, :-1].std(0)
                test = [
                    (s, u)
                    for s, u in pack(collect(name, seed + 900, True, h + 8))
                    if len(u) > 8
                ]
                prefix = corrupt(
                    [(s[:9], u[:8]) for s, u in test], scale, 0.05, 0, seed + 2000, ang
                )
                obs, a = map(np.stack, zip(*prefix))
                suffix = [(s[8:], u[8:]) for s, u in test]
                start = np.stack([s[0] for s, u in suffix])
                for method, x in [
                    ("last", obs[:, -1]),
                    ("prefix", model.condition(obs, a, observed_scale)),
                ]:
                    for row in measure(model, suffix, scale, ang, h, x - start):
                        out.writerow([name, seed, method, *row])
                f.flush()
                print(name, seed, flush=True)


if __name__ == "__main__":
    run()
