"""Paired SECA timing with separated history, feedback, validation, and test."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from types import ModuleType
from zipfile import ZipFile

import numpy as np
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_linnerud,
)

from .adaptive_argmax import AdaptiveArgmax
from .certified_argmax import CertifiedArgmax
from .fusionbench import regression


def run(legacy, model, learn, validation, test, repeats, seed):
    rng = np.random.default_rng(seed)
    records = []
    reference = [model.full(query) for query in test]
    for _ in range(repeats):
        for index in rng.permutation(5):
            method = ["screen", "original", "tuned", "full", "batch"][index]
            start = perf_counter()
            adaptation = None
            if method in ("original", "tuned"):
                cls = legacy if method == "original" else AdaptiveArgmax
                learner = cls(model, max_rank=min(12, model.d), max_attempts=1)
                before = [learner.predict(x) for x in learn]
                update = learner.adapt(validation, horizon=len(test), add_rank=4)
                adaptation = asdict(update)
                if not np.isfinite(update.break_even_queries):
                    adaptation["break_even_queries"] = None
                predict = learner.predict
            else:
                predict = model.predict if method == "screen" else model.predict_full
                before = (
                    model.predict_full_batch(learn)
                    if method == "batch"
                    else [predict(query) for query in learn]
                )
            after_feedback = perf_counter()
            out = (
                model.predict_full_batch(test)
                if method == "batch"
                else [predict(query) for query in test]
            )
            done = perf_counter()
            assert [winner for winner, _ in out] == reference
            if method in ("original", "tuned"):
                assert learner.verify_receipt(learn[0], *before[0])
                assert learner.verify_receipt(test[0], *out[0])
            records.append(
                dict(
                    method=method,
                    feedback_s=after_feedback - start,
                    test_s=done - after_feedback,
                    total_s=done - start,
                    matches=len(test),
                    adaptation=adaptation,
                )
            )
    return records


def real(data, seed):
    order = np.random.default_rng(seed).permutation(len(data.data))
    w, queries = np.split(data.data[order], [len(order) // 2])

    def unit(x):
        return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30)).astype(
            "f"
        )

    history, learn, valid, test = np.split(unit(queries), [32, 96, 160])
    model = CertifiedArgmax.from_queries(unit(w), history, rank=4)
    return model, learn, valid, test


def shift(seed):
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=(8192, 192)).astype("f")
    directions = np.linalg.qr(rng.normal(size=(192, 8)))[0].T
    history = rng.normal(size=(64, 4)) @ directions[:4]
    later = 0.12 * rng.normal(size=(1152, 4)) @ directions[:4]
    later += rng.normal(size=(1152, 4)) @ directions[4:]
    learn, validation, test = np.split(later.astype("f"), [64, 128])
    return (
        CertifiedArgmax.from_queries(weights, history, rank=4),
        learn,
        validation,
        test,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("original_zip", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    legacy = ModuleType("crs_next._original_adaptive")
    # Compare the archived implementation on the same weight and certificate
    # kernels. Load only the exact user-supplied reference source.
    import sys

    sys.modules[legacy.__name__] = legacy
    with ZipFile(args.original_zip) as archive:
        source = archive.read("CRS/crs_next/adaptive_argmax.py")
    exec(compile(source, str(args.original_zip), "exec"), legacy.__dict__)
    output = {}
    for name, dataset in [
        ("digits", load_digits()),
        ("wdbc", load_breast_cancer()),
        ("synthetic_shift", None),
    ]:
        output[name] = []
        for seed in (24019, 24020, 24021):
            panel = shift(seed) if dataset is None else real(dataset, seed)
            output[name].append(
                dict(
                    seed=seed,
                    rows=panel[0].n,
                    dimension=panel[0].d,
                    test=len(panel[-1]),
                    timings=run(legacy.AdaptiveArgmax, *panel, args.repeats, seed),
                )
            )
        print(name, flush=True)
    dia, lin = load_diabetes(), load_linnerud()
    output["regression"] = [
        regression("diabetes", dia.data[:, :3], dia.target),
        regression("linnerud", lin.data, lin.target[:, 2]),
    ]
    Path("results/seca_tuning.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
