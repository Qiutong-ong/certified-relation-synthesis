"""New table checks, repeated group splits and chronological offset checks."""

import numpy as np
from pathlib import Path
import sys, zipfile, json
from .evaluate import industrial, transfer
from .retry import error
from .calibration import offset
from . import solve


def external(folder):
    import pandas as pd

    with zipfile.ZipFile(folder / "275.zip") as f:
        data = pd.read_csv(f.open("day.csv"))
        x = data[
            [
                "season",
                "mnth",
                "holiday",
                "weekday",
                "workingday",
                "weathersit",
                "temp",
                "atemp",
                "hum",
                "windspeed",
            ]
        ].values.astype(float)
        y = data["cnt"].to_numpy(float)
        yield "bike", "time", [
            (x[g], y[g]) for g in (slice(0, 438), slice(438, 584), slice(584, None))
        ]
    with zipfile.ZipFile(folder / "374.zip") as f:
        data = pd.read_csv(f.open("energydata_complete.csv"))
        # Next 10-minute interval, using only past measured sensors and calendar time.
        dt = pd.to_datetime(data.date)
        x = np.c_[data.iloc[:, 3:-2].values, dt.dt.hour, dt.dt.dayofweek][:-1]
        y = data.Appliances.to_numpy(float)[1:]
        yield "appliances", "time", [
            (x[g], y[g])
            for g in (slice(0, 11840), slice(11840, 15787), slice(15787, None))
        ]
    with zipfile.ZipFile(folder / "243.zip") as f:
        a = np.loadtxt(f.open("yacht_hydrodynamics.data"))
        _, ids = np.unique(a[:, :5], axis=0, return_inverse=True)
        rank = np.random.default_rng(4281).permutation(ids.max() + 1)[ids] / (
            ids.max() + 1
        )
        yield "yacht", "group", [
            (a[g, :-1], a[g, -1])
            for g in (rank < 0.6, (rank >= 0.6) & (rank < 0.8), rank >= 0.8)
        ]


def run(folder, method, out):
    from itertools import chain

    with open(out, "w") as f:
        for n, k, ((x, y), (v, u), (t, z)) in chain(
            external(folder),
            industrial(folder, seeds=range(151, 157)),
            transfer(folder),
        ):
            if n in ("red", "white"):
                continue
            if method == "trees":
                from sklearn.ensemble import ExtraTreesRegressor

                model = ExtraTreesRegressor(
                    n_estimators=200, n_jobs=1, random_state=531
                ).fit(x, y)
            else:
                model = solve(x, y, v, u, mode="stable")
            shift = offset(u, model.predict(v)) if n in ("CO", "NOX") else 0.0
            p = model.predict(t)
            print(
                json.dumps(
                    dict(
                        name=n,
                        case=k,
                        method=method,
                        n=len(y),
                        valid=len(u),
                        test=len(z),
                        nrmse=error(z, p),
                        offset=shift,
                        adjusted=error(z, p + shift),
                    )
                ),
                file=f,
                flush=True,
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
