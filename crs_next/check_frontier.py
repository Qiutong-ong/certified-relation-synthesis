"""Check every issued prefix and paired seed differences against the release tables."""

import numpy as np
import pandas as pd


def main():
    a = pd.read_csv("results/frontier.csv")
    d = pd.read_csv("results/frontier_paths.csv")
    index = ["env", "seed", "noise", "tolerance"]
    if len(a) != 600 or len(d) != 36000 or d.duplicated(index + ["id"]).any():
        raise ValueError("incomplete trials")
    for method in ["dev3", "lgbm", "lgbm_plus", "replay", "frontier"]:
        sub = a[a.method == method].set_index(index).sort_index()
        checked = d.assign(
            safe=np.minimum(d[method], d.intact),
            issued=d[method],
            breach=d[method] > d.intact,
            zero=d[method] == 0,
        ).groupby(index)
        np.testing.assert_array_equal(checked.size(), 300)
        cols = ["issued", "safe", "breach", "zero"]
        pd.testing.assert_frame_equal(checked[cols].sum(), sub[cols], check_dtype=False)
    for c in ["safe", "breach", "zero"]:
        a[c] /= a["count"]
    print(
        a.groupby(["env", "tolerance", "method"])[["safe", "breach", "zero"]]
        .mean()
        .round(5)
        .to_string()
    )
    p = a.pivot_table(
        index=["env", "tolerance", "seed"], columns="method", values="safe"
    )
    for name, x in p.groupby(level=[0, 1]):
        diff = x.frontier - x.lgbm_plus
        boots = np.random.default_rng(6).choice(diff.to_numpy(), (10000, 10)).mean(1)
        print(
            name,
            "wins",
            int((diff > 0).sum()),
            "difference",
            diff.mean(),
            "interval",
            np.quantile(boots, [0.025, 0.975]),
        )
    for file, n, groups in [
        ("gravity", 60, ["gravity", "calibration", "alpha"]),
        ("transport", 90, ["gravity", "policy"]),
        ("replay_cpu", 15, ["env"]),
    ]:
        df = pd.read_csv("results/" + file + ".csv")
        if len(df) != n or df.isna().any().any():
            raise ValueError(file)
        for c in ["safe", "breach", "zero", "breaches", "intact", "issued"]:
            if c in df:
                df[c] /= df["count"]
        print(df.groupby(groups).mean(numeric_only=True).round(5).to_string())
    print("CPU time ratio", df.python_s.sum() / df.native_s.sum())


if __name__ == "__main__":
    main()
