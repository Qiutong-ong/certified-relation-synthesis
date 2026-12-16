"""Held-out evaluation of certificate cost and symbolic stability."""

import gzip
import io
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from sklearn.datasets import load_diabetes, load_linnerud

from crs_v05.precondition import solve_preconditioned, solve_residual
from crs_v05.synth import Search, cost, solve

from .certified_argmax import CertifiedArgmax
from .coordinate_argmax import CoordinateArgmax, coordinate_order


def normalize(raw):
    x = raw.reshape(len(raw), -1).astype("f")
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)


def fashion(path):
    with gzip.open(path, "rb") as f:
        f.read(16)
        return np.frombuffer(f.read(), dtype="u1").reshape(-1, 784)


def recall(train, test, seed):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(len(train))[:12320]
    w = normalize(train[ids[:12000]])
    history = normalize(train[ids[12000:12256]])
    validate = normalize(train[ids[12256:]])
    query = normalize(test[rng.permutation(len(test))[:384]])
    base = CertifiedArgmax.from_queries(w, history[:64], rank=8, quotient=False)
    choices = {}
    costs = {}
    for objective in ("energy", "margin"):
        start = perf_counter()
        order = coordinate_order(base, history, objective=objective)
        best = {}
        for groups in (1, 4):
            candidates = []
            for prefix in (112, 176, 240, 320):
                model = CoordinateArgmax(base, order, prefix, groups=groups)
                remaining = np.mean(
                    [model.predict(q)[1].evaluated_rows for q in validate]
                )
                candidates.append((prefix * base.n + remaining * base.d, prefix, model))
            best[groups] = min(candidates, key=lambda v: v[0])[1:]
        costs[objective] = perf_counter() - start
        for groups, (prefix, model) in best.items():
            choices[f"{objective}_{groups}"] = (prefix, model.predict)

    choices.update(full=(base.d, base.predict_full), projection=(8, base.predict))
    rows = {key: [] for key in [*choices, "batch"]}
    reference = [i for i, _ in base.predict_full_batch(query)]
    for _ in range(3):
        for method in rng.permutation(list(rows)):
            start = perf_counter()
            result = (
                base.predict_full_batch(query)
                if method == "batch"
                else [choices[method][1](x) for x in query]
            )
            rows[method].append(perf_counter() - start)
            assert [i for i, _ in result] == reference
            assert base.verify_receipt(query[0], *result[0])
            remaining = np.mean([r.evaluated_rows for _, r in result])
            if method in choices:
                choices[method] = (*choices[method][:2], float(remaining))
    return dict(
        seed=seed,
        queries=len(query),
        build_s=costs,
        outcomes={
            k: dict(
                seconds=median(v),
                prefix=choices[k][0] if k in choices else base.d,
                evaluated_rows=choices[k][-1] if k in choices else base.n,
            )
            for k, v in rows.items()
        },
    )


def symbolic(dataset, x, y, methods=("seca2", "context", "guard")):
    outcomes = []
    for seed in (772, 773, 774, 775, 776):
        order = np.random.default_rng(seed).permutation(len(x))
        train, validate, test = np.split(
            order, [min(180, len(x) // 2), min(240, len(x) * 3 // 4)]
        )
        xx, yy, vv, vy = x[train], y[train], x[validate], y[validate]
        stats = {}
        for method in methods:
            start = perf_counter()
            if method == "seca2":
                model = solve(xx, yy, vv, vy, mode="symbolic", refinement=True)
            elif method == "residual":
                model = solve_residual(xx, yy, vv, vy)
            elif method == "preconditioned":
                model = solve_preconditioned(xx, yy, vv, vy)
            else:
                with np.errstate(all="ignore"):
                    search = Search(xx, yy, vv, vy, refinement=True, guarded=True)
                    model = search.find()
                    if method == "guard":
                        model = search.guarded_pick()
            error = model.predict(x[test]) - y[test]
            stats[method] = dict(
                nrmse=float(np.sqrt(np.mean(error**2)) / np.std(y[test])),
                complexity=sum(cost(n) + 2 for n in model.nodes),
                seconds=perf_counter() - start,
                expression=model.expression,
            )
        outcomes.append(dict(seed=seed, n=len(test), outcomes=stats))
    return dict(dataset=dataset, splits=outcomes)


def main():
    data = Path(sys.argv[1])
    uci = Path(sys.argv[2])
    result = {}
    output = Path("results/seca3.json")

    def save():
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    if not {
        "symbolic-only",
        "precondition-only",
        "residual-only",
        "confirm",
    }.intersection(sys.argv):
        mnist = np.load(data / "mnist.npz")
        datasets = {
            "mnist": (mnist["x_train"], mnist["x_test"]),
            "fashion": (
                fashion(data / "fashion-train.gz"),
                fashion(data / "fashion-t10k.gz"),
            ),
        }
        for name, (train, test) in datasets.items():
            result[name] = []
            for seed in (71121, 71122, 71123):
                result[name].append(recall(train, test, seed))
                print(name, seed, flush=True)
                save()
    elif output.exists():
        result = json.loads(output.read_text())
    residual = "residual-only" in sys.argv
    preconditioned = "precondition-only" in sys.argv
    if preconditioned:
        output = Path("results/symbolic_precondition.json")
        result = {}
    if residual:
        output = Path("results/symbolic_residual.json")
        result = {}
    result["symbolic"] = []
    dia, lin = load_diabetes(), load_linnerud()
    tasks = [
        ("diabetes", dia.data[:, :3], dia.target),
        ("linnerud", lin.data, lin.target[:, 2]),
    ]
    for key, filename, name in (
        (243, "yacht_hydrodynamics.data", "yacht"),
        (291, "airfoil_self_noise.dat", "airfoil"),
    ):
        with ZipFile(uci / f"{key}.zip") as archive:
            x = np.loadtxt(io.BytesIO(archive.read(filename)))
        tasks.append((name, x[:, :-1], x[:, -1]))
    if "confirm" in sys.argv:
        import pandas as pd

        tasks = []
        for key, filename, name, ignored in (
            (165, "Concrete_Data.xls", "concrete", 1),
            (242, "ENB2012_data.xlsx", "energy_heating", 2),
        ):
            with ZipFile(uci / f"{key}.zip") as archive:
                df = pd.read_excel(io.BytesIO(archive.read(filename))).dropna(how="all")
            array = df.to_numpy(float)
            tasks.append((name, array[:, :-ignored], array[:, -ignored]))
        output = Path("results/symbolic_confirm.json")
        result = {"symbolic": []}
    for name, x, y in tasks:
        methods = (
            ("preconditioned",) if preconditioned else ("seca2", "context", "guard")
        )
        if residual:
            methods = ("residual",)
        if "confirm" in sys.argv:
            methods = ("seca2", "residual")
        result["symbolic"].append(symbolic(name, x, y, methods=methods))
        print(name, flush=True)
        save()


if __name__ == "__main__":
    main()
