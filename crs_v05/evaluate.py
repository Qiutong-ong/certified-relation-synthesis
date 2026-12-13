"""Evaluation on disjoint grouped UCI records and the three PMLB Feynman volumes."""

import io, zipfile, time, sys, json
from pathlib import Path
import numpy as np
from .retry import error


def industrial(folder, seeds=range(71, 77)):
    import pandas as pd

    for code, filename, key in [
        (294, "CCPP/Folds5x2_pp.xlsx", "power"),
        (165, "Concrete_Data.xls", "concrete"),
        (291, "airfoil_self_noise.dat", "airfoil"),
        (242, "ENB2012_data.xlsx", "energy"),
    ]:
        with zipfile.ZipFile(folder / (str(code) + ".zip")) as z:
            buf = io.BytesIO(z.read(filename))
        a = (
            np.loadtxt(buf)
            if code == 291
            else pd.read_excel(buf).dropna(axis=1, how="all").dropna().to_numpy(float)
        )
        x = a[:, :-1] if code != 242 else a[:, :8]
        y = a[:, -1] if code != 242 else a[:, 8]
        # Airfoil: hold out entire test settings across frequencies.
        # Concrete: hold out mixes across ages. Energy: hold out building geometry.
        group = {291: x[:, 1:], 165: x[:, :-1], 242: x[:, :5]}.get(code, x)
        _, ids = np.unique(group, axis=0, return_inverse=True)
        for seed in seeds:
            ranks = np.random.default_rng(seed).permutation(ids.max() + 1)[ids]
            f = ranks / (ids.max() + 1)
            split = [f < 0.6, (f >= 0.6) & (f < 0.8), f >= 0.8]
            yield key, str(seed), [(x[t], y[t]) for t in split]


def transfer(folder):
    import pandas as pd

    with zipfile.ZipFile(folder / "551.zip") as z:
        series = [
            pd.read_csv(z.open(f"gt_{year}.csv")).to_numpy(float)
            for year in range(2011, 2016)
        ]
        for col, name in [(9, "CO"), (10, "NOX")]:
            yield name, "2015", [
                (a[:, :9], a[:, col])
                for a in (np.vstack(series[:3]), series[3], series[4])
            ]
    with zipfile.ZipFile(folder / "186.zip") as z:
        for color in ("red", "white"):
            a = pd.read_csv(z.open(f"winequality-{color}.csv"), sep=";").to_numpy(float)
            _, ids = np.unique(a[:, :-1], axis=0, return_inverse=True)
            rank = np.random.default_rng(571).permutation(ids.max() + 1)[ids] / (
                ids.max() + 1
            )
            yield color, "571", [
                (a[t, :-1], a[t, -1])
                for t in (rank < 0.6, (rank >= 0.6) & (rank < 0.8), rank >= 0.8)
            ]


def physics(folder):
    for noise in (0.0, 0.05):
        for file in sorted(folder.glob("feynman_*.npz")):
            d = np.load(file)
            x, y = d["x"], d["y"].copy()
            y[:192] += (
                np.random.default_rng(530).normal(size=192) * noise * y[:128].std()
            )
            yield file.stem, str(noise), [
                (x[:128], y[:128]),
                (x[128:192], y[128:192]),
                (x[192:], y[192:]),
            ]


def run(method, problem, folder, out):
    from . import solve

    with open(out, "w") as f:
        for n, case, ((x, y), (v, u), (t, z)) in problem(folder):
            if method == "PySR" and problem is industrial and case != "71":
                continue
            start = time.perf_counter()
            if method == "PySR":
                from .retry import fit

                m, i, _ = fit(x, y, v, u)
                pred = m.predict(t, index=i)
            elif method == "trees":
                from sklearn.ensemble import ExtraTreesRegressor

                m = ExtraTreesRegressor(n_estimators=200, random_state=531, n_jobs=1)
                pred = m.fit(x, y).predict(t)
            else:
                m = solve(x, y, v, u, mode=method)
                pred = m.predict(t)
            err = error(z, pred)
            row = dict(
                name=n,
                case=case,
                method=method,
                n=len(y),
                valid=len(u),
                test=len(z),
                nrmse=err,
                seconds=time.perf_counter() - start,
            )
            print(json.dumps(row), file=f, flush=True)


if __name__ == "__main__":
    method, kind, folder, out = sys.argv[1:]
    run(
        method,
        {"physics": physics, "industrial": industrial, "transfer": transfer}[kind],
        Path(folder),
        out,
    )
