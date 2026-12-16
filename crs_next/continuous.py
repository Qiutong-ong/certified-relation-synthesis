"""Compile numeric CRS expressions to a single CPU loop on continuous samples."""

import ctypes as ct
import math
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from crs_v05.bank import check_node


def expression(model, width, factor=True, column=False):
    if type(width) is not int or width < 1:
        raise ValueError("invalid width")

    def number(a):
        a = float(a)
        if not math.isfinite(a):
            raise ValueError("invalid coefficient")
        return a.hex()

    lines = []
    seen = {}

    def emit(n):
        if type(n) is int:
            return f"x[i+n*{n}]" if column else f"x[i*{width}+{n}]"
        if type(n) is float:
            return number(n)
        op = n[0]
        args = [emit(t) for t in n[1:]]
        key = (op, *args)
        if key not in seen:
            if op in ("+", "-", "*", "/"):
                expr = (" " + op + " ").join(args)
            elif op == "^":
                expr = f"std::pow({args[0]},{args[1]})"
            else:
                fn = {
                    k: k for k in ["abs", "log", "sqrt", "sin", "cos", "log1p", "exp"]
                }[op]
                expr = f"std::{fn}({args[0]})"
            name = f"t{len(seen)}"
            seen[key] = name
            lines.append(f"const double {name}={expr};")
        return seen[key]

    terms = []
    for n, a in zip(model.nodes, model.weights, strict=True):
        n = check_node(n, width)
        if factor and isinstance(n, tuple) and n[0] == "*":
            terms.append((number(a), emit(n[1]), emit(n[2])))
        else:
            terms.append((number(a), emit(n)))
    # Extract the most reused factor, consuming each edge exactly once.
    parts = []
    while factor and terms:
        counts = Counter(t for term in terms for t in dict.fromkeys(term[1:]))
        pivot, count = counts.most_common(1)[0]
        if count < 2:
            break
        branch = []
        rest = []
        for term in terms:
            if pivot in term[1:]:
                tmp = list(term)
                tmp.pop(tmp.index(pivot, 1))
                branch.append("*".join(tmp))
            else:
                rest.append(term)
        parts.append(pivot + "*(" + " + ".join(branch) + ")")
        terms = rest
    parts.extend("*".join(t) for t in terms)
    result = " + ".join([number(model.bias), *parts])
    return lines, result


def source(model, width, factor=True, column=False):
    lines, result = expression(model, width, factor, column)
    return (
        """#include <cmath>
    extern "C" void run(const double* __restrict x, double* __restrict y, long n){
    #pragma omp simd
    for(long i=0;i<n;++i){
    """
        + "\n".join(lines)
        + "\ny[i]="
        + result
        + ";}}"
    )


class Continuous:
    def __init__(self, model, width, *, factor=True, column=False):
        code = source(model, width, factor, column)
        self._order = "F" if column else "C"
        self._width = width
        with tempfile.TemporaryDirectory() as d:
            so = str(Path(d) / "expr.so")
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-march=native",
                    "-fopenmp-simd",
                    "-ffp-contract=off",
                    "-fno-math-errno",
                    "-shared",
                    "-fPIC",
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    so,
                ],
                input=code.encode(),
                check=True,
            )
            self._run = ct.CDLL(so).run
        self._run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_long]
        self._run.restype = None

    def predict(self, x):
        x = np.require(x, dtype=np.float64, requirements=[self._order, "A"])
        if x.ndim != 2 or x.shape[1] != self._width or not np.isfinite(x).all():
            raise ValueError("invalid inputs")
        out = np.empty(len(x))
        self._run(x.ctypes.data, out.ctypes.data, len(x))
        if not np.isfinite(out).all():
            raise ArithmeticError("nonfinite result")
        return out
