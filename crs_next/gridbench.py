import csv
import time
from pathlib import Path

import numba
import numpy as np

from crs_v05 import solve
from crs_v05.bank import check_node
from crs_v05.evaluate import industrial

from .grid import Grid


def native(m, axes):
    # Code is generated exclusively from validated operators and numeric literals.
    def emit(n):
        if type(n) == int:
            return f"a[{n},c[i,{n}]]"
        if type(n) == float:
            return repr(n)
        if len(n) == 2:
            return f"np.{n[0]}({emit(n[1])})"
        return "(" + emit(n[1]) + ("**" if n[0] == "^" else n[0]) + emit(n[2]) + ")"

    src = "def run(c,a):\n y=np.empty(len(c))\n for i in range(len(c)):\n  s=" + repr(
        float(m.bias)
    )
    for w, n in zip(m.weights, m.nodes):
        src += "\n  s+=" + repr(float(w)) + "*" + emit(check_node(n, len(axes)))
    env = {"np": np}
    exec(src + "\n  y[i]=s\n return y", env)  # noqa: S102 - numeric AST compiled only in benchmark
    fn = numba.njit(env["run"])
    a = np.zeros((len(axes), max(map(len, axes))))
    for j, axis in enumerate(axes):
        a[j, : len(axis)] = axis
    return lambda c: fn(c, a)


def main():
    with open("results/grid.csv", "w") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "table",
                "terms",
                "tiles",
                "bytes",
                "setup_s",
                "rows",
                "native_s",
                "grid_s",
                "maxabs",
            ]
        )
        for name, _, ((X, y), (V, v), _) in industrial(Path("../uci05"), [71]):
            m = solve(X, y, V, v, mode="stable")
            axes = [
                np.unique(col)[:64]
                if len(np.unique(col)) <= 64
                else np.quantile(col, np.linspace(0, 1, 64))
                for col in X.T
            ]
            start = time.perf_counter()
            grid = Grid(m, axes)
            setup = time.perf_counter() - start
            ref = native(m, axes)
            rng = np.random.default_rng(710)
            elapsed = [[], []]
            err = 0
            for j in range(65):
                c = rng.integers(0, grid.sizes, size=(32768, len(axes)), dtype=np.int32)
                res = [None, None]
                for k in (j % 2, 1 - j % 2):
                    start = time.perf_counter()
                    res[k] = (ref, grid.predict)[k](c)
                    if j:
                        elapsed[k].append(time.perf_counter() - start)
                np.testing.assert_allclose(*res, rtol=1e-10, atol=1e-9)
                err = max(err, np.max(abs(res[0] - res[1])))
            row = [
                name,
                len(m.nodes),
                len(grid.tiles),
                sum(t.nbytes for _, t in grid.tiles),
                setup,
                64 * len(c),
                *map(sum, elapsed),
                err,
            ]
            out.writerow(row)
            print(row, flush=True)


if __name__ == "__main__":
    main()
