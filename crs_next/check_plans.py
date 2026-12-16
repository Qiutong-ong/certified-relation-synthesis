"""Recompute rollout metrics from per-trajectory records and check work accounting."""

import numpy as np
import pandas as pd


def run():
    raw = pd.read_csv("results/decisions.csv")
    gates = pd.read_csv("results/gates.csv")
    joint = pd.read_csv("results/joint.csv")
    sched = pd.read_csv("results/allocation.csv")
    timings = pd.read_csv("results/runtime.csv")
    if [len(x) for x in (raw, gates, joint, sched, timings)] != [
        18000,
        240,
        90,
        180,
        30,
    ]:
        raise ValueError("missing results")
    keys = ["env", "seed", "noise", "tolerance"]
    if raw.duplicated(keys + ["id"]).any():
        raise ValueError("duplicate trajectories")
    for row in gates.itertuples():
        g = raw[
            (raw.env == row.env)
            & (raw.seed == row.seed)
            & (raw.noise == row.noise)
            & (raw.tolerance == row.tolerance)
        ]
        lengths = g[row.method]
        np.testing.assert_array_equal(
            [
                len(g),
                lengths.sum(),
                np.minimum(lengths, g.safe_available).sum(),
                (lengths > g.safe_available).sum(),
                (lengths == 0).sum(),
            ],
            [row.count, row.issued, row.safe, row.breaches, row.zero],
        )
        if row.method == "risk":
            np.testing.assert_equal(
                row.used, row.issued + (lengths < row.horizon).sum()
            )
    np.testing.assert_array_equal(sched.used, sched.issued)
    np.testing.assert_array_equal(
        sched.used, sched.fraction * sched.horizon * sched["count"]
    )
    joint["capacity"] = joint.env.str.startswith("Cart").map({True: 3000, False: 48000})
    if (joint.query("policy=='joint'").eval("work>capacity/2")).any():
        raise ValueError("budget exceeded")
    for d in (gates, sched, joint):
        d[["issued", "safe", "breaches"]] = d[["issued", "safe", "breaches"]] / 300
    print(
        gates.groupby(["env", "tolerance", "method"])[["issued", "safe", "breaches"]]
        .mean()
        .round(4)
        .to_string()
    )
    print(
        sched.groupby(["env", "fraction", "method"])[["safe", "breaches", "seconds"]]
        .mean()
        .round(5)
    )
    print(
        joint.groupby(["env", "policy"])[
            ["safe", "breaches", "work", "calls", "seconds"]
        ]
        .mean()
        .round(5)
    )
    print("Native ratio", timings.python_s.sum() / timings.native_s.sum())
    print("History ratio", timings.old_s.sum() / timings.new_s.sum())


if __name__ == "__main__":
    run()
