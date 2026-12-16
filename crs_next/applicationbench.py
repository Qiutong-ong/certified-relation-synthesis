"""Backtest raw-unit use cases. Intervals are marginal and retrospective."""

import csv

import numpy as np

from .realbench import history, outcome
from .realdata import load
from .services import CoverageTracker, PanelForecast


def run(weekly=False):
    with open(
        "results/application_weekly.csv" if weekly else "results/application.csv", "w"
    ) as f:
        out = csv.writer(f)
        out.writerow(
            [
                "panel",
                "origin",
                "horizon",
                "valid",
                "absolute_error",
                "day_absolute_error",
                "covered",
                "width",
                "peak_error",
                "tracked",
                "tracked_width",
            ]
        )
        for name in ["beijing", "electricity", "pems08", "traffic", "solar", "pems04"]:
            raw, mask, p = load(name)
            a, b, c = [int(len(raw) * v) for v in (0.6, 0.7, 0.8)]
            h = 12 if name.startswith("pems") else 24
            idx = {
                "beijing": slice(0, None, 11),
                "pems04": slice(0, None, 3),
                "pems08": slice(0, None, 3),
            }.get(name, slice(None))
            model = PanelForecast(p, weekly=weekly).fit(raw[:a], raw[a:b], mask[a:b])
            cal = np.arange(b, c - 95, 24)
            test = np.arange(c, len(raw) - 95, 24)
            model.calibrate(
                history(raw, cal),
                outcome(raw, cal)[:, :h],
                outcome(mask, cal)[:, :h],
                origins=cal,
            )
            tracker = CoverageTracker(model.radius[:, idx], model.scale[idx])
            for start in range(0, len(test), 4):
                t = test[start : start + 4]
                lo, y, hi = model.interval(history(raw, t), origins=t)
                base = raw[t[:, None] + np.arange(h) - p]
                truth = outcome(raw, t)[:, :h]
                keep = outcome(mask, t)[:, :h, idx]
                for i, origin in enumerate(t):
                    z, point, left, right, day = [
                        data[i, :, idx] for data in [truth, y, lo, hi, base]
                    ]
                    ok = keep[i]
                    low, high = tracker.bounds(point)
                    tracked = ((low <= z) & (z <= high) & ok).sum()
                    track_width = (high - low)[ok].sum()
                    tracker.update(origin, point, z, ok)
                    err = np.abs(z - point)
                    peak = (
                        abs(
                            point.sum(1, dtype=float).max()
                            - z.sum(1, dtype=float).max()
                        )
                        if name == "electricity"
                        else ""
                    )
                    out.writerow(
                        [
                            name,
                            origin,
                            h,
                            ok.sum(),
                            err[ok].sum(dtype=float),
                            np.abs(z - day)[ok].sum(dtype=float),
                            ((left <= z) & (z <= right) & ok).sum(),
                            (right - left)[ok].sum(dtype=float),
                            peak,
                            tracked,
                            track_width,
                        ]
                    )
            f.flush()
            print(name, flush=True)


if __name__ == "__main__":
    run()
    run(True)
