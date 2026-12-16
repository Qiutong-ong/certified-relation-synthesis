"""Larger run with a factorized lookup baseline and measured allocation peaks."""

import csv
import time
import tracemalloc
from pathlib import Path

import numpy as np

from crs_v05 import solve
from crs_v05.evaluate import industrial

from .grid import Grid


def run():
    with open("results/stream.csv", "w") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "table",
                "rows",
                "unmerged_s",
                "merged_s",
                "unmerged_peak",
                "merged_peak",
                "maxabs",
            ]
        )
        for name, _, ((X, y), (V, v), _) in industrial(Path("../uci05"), [71]):
            m = solve(X, y, V, v, mode="stable")
            axes = [
                np.unique(col)
                if len(np.unique(col)) <= 64
                else np.quantile(col, np.linspace(0, 1, 64))
                for col in X.T
            ]
            plans = [Grid(m, axes, merge=b) for b in (False, True)]
            start = np.zeros(2)
            peaks = []
            err = 0.0
            rng = np.random.default_rng(42)
            for j in range(769):
                c = rng.integers(
                    0, plans[0].sizes, size=(32768, len(axes)), dtype=np.int32
                )
                res = [None, None]
                for k in (j % 2, 1 - j % 2):
                    if not j:
                        tracemalloc.start()
                    t = time.perf_counter()
                    res[k] = plans[k].predict(c)
                    if j:
                        start[k] += time.perf_counter() - t
                    else:
                        peaks.append(tracemalloc.get_traced_memory()[1])
                        tracemalloc.stop()
                err = max(err, np.max(np.abs(res[0] - res[1])))
                if err > 1.0e-8:
                    raise AssertionError(err)
            out.writerow([name, j * len(c), *start, *peaks, err])
            print(name, start, peaks, err, flush=True)
            f.flush()


if __name__ == "__main__":
    run()
