import csv, json, argparse
import numpy as np
from .bank import Bank
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file")
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--mode", choices=["auto", "stable", "symbolic"], default="auto")
    p.add_argument("--save")
    a = p.parse_args()
    with open(a.file, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("missing header")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("duplicate field")
        rows = list(reader)
    if len(rows) < 20:
        raise ValueError("need at least 20 rows")
    X = np.array([[float(r[k]) for k in a.inputs] for r in rows])
    y = np.array([float(r[a.target]) for r in rows])
    b = Bank()
    info = b.learn(
        a.target, a.inputs, X, y, len(y) * 6 // 10, len(y) * 2 // 10, a.tol, mode=a.mode
    )
    print(json.dumps(info, indent=2, allow_nan=False))
    if info["status"] == "empirical" and a.save:
        if Path(a.save).exists():
            raise FileExistsError(a.save)
        b.save(a.save)


if __name__ == "__main__":
    main()
