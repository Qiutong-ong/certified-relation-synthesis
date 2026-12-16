import csv
import time
from pathlib import Path

import numpy as np

from crs_v05 import solve
from crs_v05.evaluate import industrial

from .continuous import Continuous


def main(column=False):
    with open("results/columns.csv" if column else "results/continuous.csv", "w") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "table",
                "trial",
                "rows",
                "cpp_s",
                "crs_s",
                "cpp_build",
                "crs_build",
                "absmax",
            ]
        )
        for name, _, ((x, y), (v, t), (test, _)) in industrial(Path("../uci05"), [71]):
            m = solve(x, y, v, t, mode="stable")
            plans = []
            setup = []
            for flag in [False, True]:
                start = time.perf_counter()
                plans.append(Continuous(m, x.shape[1], factor=flag, column=column))
                setup.append(time.perf_counter() - start)
                np.testing.assert_allclose(
                    plans[-1].predict(test), m.predict(test), rtol=1.0e-10, atol=1.0e-9
                )
            rng = np.random.default_rng(280)
            for j in range(5):
                elapsed = np.zeros(2)
                err = 0.0
                for b in range(16):
                    z = rng.uniform(x.min(0), x.max(0), size=(32768, x.shape[1]))
                    scores = [None, None]
                    for k in [(b + j) % 2, 1 - (b + j) % 2]:
                        start = time.perf_counter()
                        scores[k] = plans[k].predict(z)
                        elapsed[k] += time.perf_counter() - start
                    np.testing.assert_allclose(*scores, rtol=1.0e-10, atol=1.0e-9)
                    err = max(err, np.max(abs(scores[0] - scores[1])))
                out.writerow([name, j, 16 * len(z), *elapsed, *setup, err])
                f.flush()
                print(name, elapsed, flush=True)


if __name__ == "__main__":
    main()
    main(True)
