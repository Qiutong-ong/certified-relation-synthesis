"""Ablate certificate-work routing on the same official held-out image panels."""

import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from .certified_argmax import CertifiedArgmax
from .coordinate_argmax import CoordinateArgmax, LearnedPrefixArgmax, coordinate_order
from .seca3bench import fashion, normalize


def run(train, test, seed):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(len(train))[:12320]
    weights = normalize(train[ids[:12000]])
    history = normalize(train[ids[12000:12256]])
    validation = normalize(train[ids[12256:]])
    queries = normalize(test[rng.permutation(len(test))[:384]])
    base = CertifiedArgmax(weights, history[0], quotient=False)
    t = perf_counter()
    order = coordinate_order(base, history, objective="energy")
    model = LearnedPrefixArgmax(base, order, (112, 176, 240, 320), validation)
    build_s = perf_counter() - t
    fixed = min(
        (CoordinateArgmax(base, order, p) for p in (112, 176, 240, 320)),
        key=lambda m: (
            len(m.head) * base.n
            + base.d * np.mean([m.predict(x)[1].evaluated_rows for x in validation])
        ),
    )
    exact = [i for i, _ in base.predict_full_batch(queries)]
    methods = {
        "routed": model.predict,
        "fixed": fixed.predict,
        "full": base.predict_full,
    }
    timings = {k: [] for k in methods}
    work = {k: [] for k in methods}
    used_short = np.asarray(model._concentration(queries) >= model.threshold)
    for _ in range(3):
        for method in rng.permutation(list(methods)):
            start = perf_counter()
            out = [methods[method](q) for q in queries]
            timings[method].append(perf_counter() - start)
            assert [i for i, _ in out] == exact
            width = (
                np.where(used_short, len(model.short.head), len(model.long.head))
                if method == "routed"
                else len(fixed.head)
                if method == "fixed"
                else base.d
            )
            row_cost = np.array([r.evaluated_rows for _, r in out]) * base.d
            work[method].append(
                float(np.mean(width * base.n + (row_cost if method != "full" else 0)))
            )
    return dict(
        seed=seed,
        build_s=build_s,
        prefix=[len(model.short.head), len(model.long.head)],
        threshold=model.threshold if np.isfinite(model.threshold) else None,
        short_queries=int(used_short.sum()),
        fixed_prefix=len(fixed.head),
        queries=len(queries),
        seconds={k: median(v) for k, v in timings.items()},
        products_proxy={k: median(v) for k, v in work.items()},
    )


def main():
    data = Path(sys.argv[1])
    with np.load(data / "mnist.npz") as mnist:
        datasets = {
            "mnist": (mnist["x_train"], mnist["x_test"]),
            "fashion": (
                fashion(data / "fashion-train.gz"),
                fashion(data / "fashion-t10k.gz"),
            ),
        }
    out = {}
    for name, (train, test) in datasets.items():
        out[name] = [run(train, test, seed) for seed in (71121, 71122, 71123)]
        print(name, flush=True)
        Path("results/prefix_routing.json").write_text(
            json.dumps(out, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
