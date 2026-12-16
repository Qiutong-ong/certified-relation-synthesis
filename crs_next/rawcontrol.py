"""Evaluate the weekly ridge control on the exact application targets."""

import csv

import numpy as np

from .realbench import history, predictor
from .realdata import FILES, load


def run():
    with open("results/rawcontrol.csv", "w") as f:
        out = csv.writer(f)
        out.writerow(["panel", "origin", "valid", "weekly_ridge_error"])
        for name in FILES:
            raw, mask, p = load(name)
            a, b, c = [int(len(raw) * v) for v in (0.6, 0.7, 0.8)]
            mu = raw[:a].mean(0, dtype=float).astype("f")
            sd = raw[:a].std(0, dtype=float).astype("f")
            x = np.ascontiguousarray((raw - mu) / sd)
            valid, cal, test = [
                np.arange(i, j - 95, 24) for i, j in [(a, b), (b, c), (c, len(x))]
            ]
            fn = predictor("weekly_ridge", x, mask, p, a, valid, cal)
            h = 12 if name.startswith("pems") else 24
            idx = slice(None, None, 3 if h == 12 else 11 if name == "beijing" else 1)
            for start in range(0, len(test), 4):
                t = test[start : start + 4]
                pred = fn(history(x, t), t)[:, :h] * sd + mu
                for i, o in enumerate(t):
                    ok = mask[o : o + h, idx]
                    err = abs(pred[i, :, idx] - raw[o : o + h, idx])
                    out.writerow([name, o, ok.sum(), err[ok].sum(dtype=float)])
            print(name, flush=True)


if __name__ == "__main__":
    run()
