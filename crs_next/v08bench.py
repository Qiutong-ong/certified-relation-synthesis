"""Compare v0.8 with PySR and LightGBM on shared UCI splits."""
import argparse
import io
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from crs_v05 import solve_residual


def load(root, dataset):
    dataset_id, filename = {
        "concrete": (165, "Concrete_Data.xls"),
        "airfoil": (291, "airfoil_self_noise.dat"),
        "yacht": (243, "yacht_hydrodynamics.data"),
    }[dataset]
    with ZipFile(root / f"{dataset_id}.zip") as z:
        raw = io.BytesIO(z.read(filename))
    data = pd.read_excel(raw).to_numpy(float) if dataset == "concrete" else np.loadtxt(raw)
    return data[:, :-1], data[:, -1]


def mse(prediction, true):
    if not np.isfinite(prediction).all():
        return float("inf")
    return float(np.mean((prediction - true) ** 2))


def fit(method, x, y, v, target):
    if method == "CRS":
        model = solve_residual(x, y, v, target)
        return model.predict
    if method == "LightGBM":
        from lightgbm import LGBMRegressor
        grid = [LGBMRegressor(n_estimators=n, learning_rate=.05, num_leaves=k,
                              min_child_samples=8, n_jobs=1, verbosity=-1,
                              random_state=773).fit(x, y)
                for n in (150, 400) for k in (15, 31)]
        return min(grid, key=lambda model: mse(model.predict(v), target)).predict
    from pysr import PySRRegressor
    model = PySRRegressor(
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["sin", "cos", "exp", "log", "sqrt", "square"],
        constraints={"^": (-1, 3)}, maxsize=32, niterations=100,
        max_evals=60000, populations=12, population_size=30, parallelism="serial",
        deterministic=True, random_state=171, precision=64, progress=False,
        verbosity=0, temp_equation_file=True,
    )
    model.fit(x, y)
    with np.errstate(all="ignore"):
        index = min(model.equations_.index, key=lambda i: mse(model.predict(v, index=i), target))
    return lambda inputs: model.predict(inputs, index=index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("method", choices=["CRS", "PySR", "LightGBM"])
    args = parser.parse_args()
    # Warm external dependencies on a separate toy problem.
    toy = np.random.default_rng(100).uniform(1, 2, (56, 2))
    y_toy = toy[:, 0] * toy[:, 1]
    fit(args.method, toy[:40], y_toy[:40], toy[40:], y_toy[40:])
    for dataset in ("concrete", "airfoil", "yacht"):
        x, y = load(args.data, dataset)
        for seed in (772, 773, 774):
            indices = np.random.default_rng(seed).permutation(len(x))
            train, validation, test = np.split(indices, [min(180, len(x)//2), min(240, len(x)*3//4)])
            start = perf_counter()
            predict = fit(args.method, x[train], y[train], x[validation], y[validation])
            seconds = perf_counter() - start
            test_mse = mse(predict(x[test]), y[test])
            print(json.dumps(dict(dataset=dataset, seed=seed, method=args.method,
                                  train=len(train), validation=len(validation), test=len(test),
                                  nrmse=np.sqrt(test_mse)/np.std(y[test]), fit_seconds=seconds),
                             allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
