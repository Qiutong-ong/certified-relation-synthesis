"""Extend the cached two-run PySR baseline using validation scores only."""

import json, sys, time
from pathlib import Path
import numpy as np


def error(y, p):
    if not np.isfinite(p).all():
        return 1e50
    return float(np.linalg.norm(y - p) / np.linalg.norm(y - y.mean()))


def fit(x, y, v, u):
    from pysr import PySRRegressor

    guesses = (
        ["x0 * x1", "x0 / x1", "x0 + x1", "x0 - x1", "sqrt(x0 * x1)", "sin(x0 * x1)"]
        if x.shape[1] > 1
        else ["square(x0)", "exp(x0)", "sin(x0)"]
    )
    extra = dict(batching=True, batch_size=128) if len(x) > 512 else {}
    m = PySRRegressor(
        **extra,
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["square", "sqrt", "sin", "cos", "exp", "log"],
        constraints={"^": (-1, 4)},
        guesses=guesses,
        random_state=709,
        parallelism="serial",
        deterministic=True,
        niterations=300,
        maxsize=48,
        max_evals=1000000,
        populations=24,
        population_size=42,
        precision=64,
        verbosity=0,
        progress=False,
        temp_equation_file=True,
        early_stop_condition="stop_if(loss, complexity) = loss < 1e-18"
    )
    m.fit(x.copy(), y.copy())
    with np.errstate(all="ignore"):
        loss, i = min((error(u, m.predict(v, index=i)), i) for i in m.equations_.index)
    return m, i, loss


if __name__ == "__main__":
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    done = (
        {json.loads(l)["name"] for l in out.read_text().splitlines()}
        if out.exists()
        else set()
    )
    with out.open("a") as f:
        for line in (root / "results/PySR.jsonl").read_text().splitlines():
            old = json.loads(line)
            n = old["name"]
            if n in done:
                continue
            row = {
                k: old[k] for k in ("name", "validation", "nrmse", "seconds", "formula")
            }
            row["extended"] = False
            if old["validation"] > 1e-4:
                d = np.load(root / "samples" / (n + ".npz"))
                x, y = d["x"], d["y"]
                start = time.perf_counter()
                m, i, e = fit(x[:128], y[:128], x[128:192], y[128:192])
                row["seconds"] += time.perf_counter() - start
                row["extra_validation"] = e
                if e < old["validation"]:
                    with np.errstate(all="ignore"):
                        row.update(
                            extended=True,
                            validation=e,
                            nrmse=error(y[192:], m.predict(x[192:], index=i)),
                            formula=str(m.equations_.loc[i, "equation"]),
                        )
            print(json.dumps(row), file=f, flush=True)
            print(n, row["nrmse"], flush=True)
