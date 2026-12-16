"""Audit complete chronological results. --reproduce reruns all experiments."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PANELS = {
    "pems04": (16992, 921),
    "pems08": (17856, 510),
    "electricity": (26304, 321),
    "traffic": (17544, 862),
    "beijing": (35064, 132),
    "solar": (52560, 137),
}
ROOT = Path("results/real")


def methods(name):
    names = [
        "last",
        "day",
        "tree",
        "ridge",
        "nlinear",
        "dlinear",
        "weekly_ridge",
        "calendar_ridge",
        "panel",
        "phase",
        "phase_loop",
        "phase_local",
    ]
    if name != "pems04":
        names.extend(["isolated", "loop"])
    if not name.startswith("pems"):
        names.extend(["wide", "local", "recursive", "week"])
    return names


def audit():
    rows = []
    for name, (n, d) in PANELS.items():
        expected = [
            (part, t, h)
            for part, a, b in [("cal", 0.7, 0.8), ("test", 0.8, 1)]
            for t in range(int(a * n), int(b * n) - 95, 24)
            for h in [1, 24, 48, 96]
        ]
        count = None
        for method in methods(name):
            stem = ROOT / f"{name}_{method}"
            x = pd.read_csv(stem.with_suffix(".csv"))
            assert (x.panel == name).all() and (x.method == method).all()
            assert list(zip(x.part, x.origin, x.horizon)) == expected, stem
            assert ((x.observed > 0) & (x.observed <= x.horizon * d)).all()
            if count is None:
                count = x.observed
            assert count.equals(x.observed)
            assert (
                np.isfinite(x[["mse", "mae"]]).all().all()
                and (x.mse + 1e-10 >= x.mae**2).all()
            )
            panel, key, fit, predict, mem = (
                stem.with_suffix(".time").read_text().split()
            )
            assert (panel, key) == (name, method)
            for h, g in x[x.part == "test"].groupby("horizon"):
                rows.append(
                    {
                        "panel": name,
                        "channels": d,
                        "method": method,
                        "horizon": h,
                        "origins": len(g),
                        "mse": g.mse.mean(),
                        "mae": g.mae.mean(),
                        "nonoverlap_mse": g.mse.iloc[:: max(1, h // 24)].mean(),
                        "fit_s": float(fit),
                        "test_96_s": float(predict),
                        "peak_MiB": int(mem) / 1024,
                    }
                )
    result = pd.DataFrame(rows)
    result.to_csv("results/real_summary.csv", index=False)
    print(
        result[result.horizon == 96]
        .pivot(index="panel", columns="method", values="mse")
        .round(5)
        .to_string()
    )
    for suffix in ["", "_weekly"]:
        data = pd.read_csv(f"results/application{suffix}.csv")
        for name, (n, d) in PANELS.items():
            g = data[data.panel == name]
            assert list(g.origin) == list(range(int(0.8 * n), n - 95, 24))
            assert (g.valid > 0).all() and (
                g.horizon == (12 if name.startswith("pems") else 24)
            ).all()
        data = data.merge(
            pd.read_csv("results/rawcontrol.csv"),
            on=["panel", "origin", "valid"],
            how="left",
            validate="one_to_one",
        )
        assert data.weekly_ridge_error.notna().all()
        cols = [
            "weekly_ridge_error",
            "absolute_error",
            "day_absolute_error",
            "covered",
            "width",
            "tracked",
            "tracked_width",
        ]
        summary = data.groupby("panel").sum(numeric_only=True)
        out = summary[cols].div(summary.valid, axis=0)
        assert np.isfinite(out).all().all()
        out.to_csv(f"results/application{suffix}_summary.csv")
        print(suffix, out.round(5).to_string())


if __name__ == "__main__":
    if "--reproduce" in sys.argv:
        ROOT.mkdir(parents=True, exist_ok=True)
        for name in PANELS:
            for method in methods(name):
                subprocess.run(
                    [sys.executable, "-m", "crs_next.realbench", name, method],
                    check=True,
                )
        subprocess.run([sys.executable, "-m", "crs_next.applicationbench"], check=True)
        subprocess.run([sys.executable, "-m", "crs_next.rawcontrol"], check=True)
    audit()
