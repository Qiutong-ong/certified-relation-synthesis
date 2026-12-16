import csv

from .noisebench import collect, corrupt, measure, pack
from .trajectory import EventGuard, Trajectory, flatten


def run():
    name = "MountainCarContinuous-v0"
    with open("results/events.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "seed",
                "rate",
                "method",
                "rules",
                "horizon",
                "n",
                "endpoint",
                "path",
                "failed",
                "capped",
            ]
        )
        for seed in range(51, 56):
            tr = pack(collect(name, seed, False))
            scale = flatten(tr)[0][:, :-1].std(0)
            calibration = pack(collect(name, seed + 1200, True, 200, count=60, hold=14))
            test = pack(collect(name, seed + 1500, True, 200))
            for rate in [0.0, 0.05]:
                m = Trajectory(corrupt(tr, scale, rate, 0, seed + 3000, ()))
                guarded = EventGuard(m, calibration)
                for method, model in [("plain", m), ("guarded", guarded)]:
                    for row in measure(model, test, scale, (), 200, 0.0):
                        writer.writerow([seed, rate, method, len(guarded.events), *row])
                print(seed, rate, guarded.events, flush=True)


if __name__ == "__main__":
    run()
