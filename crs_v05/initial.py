"""Rebuild the two-seed baseline for volume I."""

import numpy as np
from .retry import error as score
from pathlib import Path
import time, json, sys


def pysr_fit(x, y, v, u):
    from pysr import PySRRegressor

    best = None
    log = []
    for seed in (171, 172):
        wide = seed == 171
        m = PySRRegressor(
            binary_operators=["+", "-", "*", "/"] + (["^"] if wide else []),
            unary_operators=(
                ["sin", "cos", "exp", "log", "sqrt", "square"]
                if wide
                else ["square", "sqrt"]
            ),
            constraints={"^": (-1, 3)} if wide else None,
            parallelism="serial",
            deterministic=True,
            random_state=seed,
            precision=64,
            niterations=100,
            populations=15,
            population_size=33,
            maxsize=32,
            max_evals=500000,
            early_stop_condition="stop_if(loss, complexity) = loss < 1e-18",
            progress=False,
            verbosity=0,
            temp_equation_file=True,
        )
        m.fit(x.copy(), y.copy())
        candidates = []
        for idx, row in m.equations_.iterrows():
            with np.errstate(all="ignore"):
                e = score(u, m.predict(v, index=idx))
            candidates.append(dict(seed=seed, formula=str(row.equation), valid=e))
            if best is None or e < best[0]:
                best = e, m, idx, str(row.equation)
        log.append(candidates)
    e, m, idx, formula = best
    return lambda X: m.predict(X, index=idx), formula, e, log


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (root / "results").mkdir(exist_ok=True)
    a = np.random.default_rng(341).uniform(1, 2, (192, 3))
    b = a[:, 0] * a[:, 1] + a[:, 2]
    pysr_fit(a[:128], b[:128], a[128:], b[128:])
    with (root / "results/PySR.jsonl").open("x") as f:
        for file in sorted((root / "samples").glob("feynman_I_*.npz")):
            d = np.load(file)
            x, y = d["x"], d["y"]
            start = time.perf_counter()
            pred, formula, e, _ = pysr_fit(x[:128], y[:128], x[128:192], y[128:192])
            elapsed = time.perf_counter() - start
            with np.errstate(all="ignore"):
                err = score(y[192:], pred(x[192:]))
            print(
                json.dumps(
                    dict(
                        name=file.stem,
                        validation=e,
                        nrmse=err,
                        seconds=elapsed,
                        formula=formula,
                    )
                ),
                file=f,
                flush=True,
            )
