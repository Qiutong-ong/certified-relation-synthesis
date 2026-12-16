"""Hold out new parameter settings and actions. Never give gravity to the estimator."""

import csv
from time import perf_counter

import numpy as np

from .frontier import FrontierPlanner, Replay
from .horizon import Horizon, PrefixGate
from .horizonbench import collect, generate, names, pack
from .trajectory import wrap
from .transport import transport


def run(loader=None):
    with open("results/transport.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "seed",
                "gravity",
                "policy",
                "fit_seconds",
                "validation_before",
                "validation_after",
                "path_rmse",
                "issued",
                "safe",
                "breach",
                "zero",
                "count",
            ]
        )
        name = names[1]
        for seed in range(106, 111):
            model, scale, states, base = (
                loader(1, seed) if loader else generate(name, seed)
            )
            raw, actions, _, _ = base[0]
            old = Replay(Horizon(model, states), raw[:90], actions[:90])
            prior = FrontierPlanner(old, native=True)
            control = FrontierPlanner(
                Replay.from_model(Horizon(model, states), model), native=True
            )
            for g in [9.0, 10.0, 11.0]:

                def sample(part, seed=seed, g=g, scale=scale):
                    data = pack(
                        collect(
                            name,
                            seed + part * 8000,
                            True,
                            168,
                            count=300,
                            hold=4,
                            gravity=g,
                        )
                    )
                    s, u = map(np.stack, zip(*data))
                    rng = np.random.default_rng(seed + part * 20000)
                    rates = rng.choice([0.01, 0.05, 0.12], size=(len(s), 1, 1))
                    obs = wrap(
                        s[:, :9] + rng.normal(size=s[:, :9].shape) * scale * rates, (0,)
                    )
                    return data, obs, u[:, :8], u[:, 8:], s[:, 9:]

                local, *cal = sample(12)
                _, *test = sample(13)
                tic = perf_counter()
                tuned, (before, after) = transport(model, local[:12])
                fit = perf_counter() - tic
                engine = Horizon(tuned, states)
                new = Replay.from_model(engine, tuned)
                planner = FrontierPlanner(new, native=True)
                for label, p in [
                    ("recalibrate", prior),
                    ("transport", planner),
                    ("control", control),
                ]:

                    def measure(batch, p=p, scale=scale):
                        y, s = p.score(*batch[:3], 0.15)
                        err = np.sqrt(
                            np.mean((wrap(y - batch[3], (0,)) / scale) ** 2, axis=2)
                        )
                        return s, err

                    calibration = measure([x[12:] for x in cal])
                    sc, err = measure(test)
                    for alpha in [0.1, 0.075]:
                        gate = PrefixGate.fit(*calibration, tolerance=0.15, alpha=alpha)
                        lens = gate.lengths(sc)
                        first = np.where(err > 0.15, np.arange(160), 160).min(1)
                        writer.writerow(
                            [
                                seed,
                                g,
                                label if alpha == 0.1 else label + "_075",
                                fit if label == "transport" else 0,
                                before,
                                after,
                                np.sqrt(np.mean(err**2)),
                                lens.sum(),
                                np.minimum(lens, first).sum(),
                                (lens > first).sum(),
                                (lens == 0).sum(),
                                len(lens),
                            ]
                        )
                f.flush()
            print(seed, flush=True)


if __name__ == "__main__":
    run()
