"""Compute paired seed wins from the distributed trial records."""

from pathlib import Path

import pandas as pd


def main():
    root = Path("results")

    def paths(file, rows):
        d = pd.read_csv(root / file)
        if len(d) != rows or d.path.isna().any():
            raise ValueError(file)
        z = d[
            (d.horizon == d.groupby("env").horizon.transform("max"))
            & (d.init == 0)
            & (d.train != "clean")
        ]
        return z.pivot(index=["env", "train", "seed"], columns="method", values="path")

    p = paths("noise.csv", 3600).join(
        paths("integral.csv", 1440).add_prefix("extended_")
    )
    if p.shape != (45, 7) or p.isna().any().any():
        raise ValueError("unpaired trials")
    print(p.groupby(level=[0, 1]).mean().round(5).to_string())
    print(
        "Trajectory wins", p.drop(columns="trajectory").gt(p.trajectory, axis=0).sum()
    )
    for file, h, index in [
        ("events", 200, ["rate", "method"]),
        ("history", None, ["env", "method"]),
    ]:
        d = pd.read_csv(root / (file + ".csv"))
        end = h if h else d.groupby("env").horizon.transform("max")
        print(d[d.horizon == end].groupby(index)[["endpoint", "path"]].mean())
    d = pd.read_csv(root / "labels.csv")
    print(d.pivot_table(index="noise", columns="method", values="nrmse").round(5))


if __name__ == "__main__":
    main()
