"""Regenerate a scorecard from the complete row-level evaluation logs."""

from pathlib import Path
import json, sys
from math import comb
import numpy as np


def load(folder, name, count):
    rows = list(map(json.loads, (folder / name).read_text().splitlines()))
    assert (
        len(rows) == count and len({(r["name"], r.get("case")) for r in rows}) == count
    )
    return rows


def metrics(rows):
    e = np.array([r["nrmse"] for r in rows])
    return f"{len(e)} | {sum(e<=1e-4)} | {sum(e**2<.001)} | {np.median(1-e**2):.6f} | {sum(e>=1e49)}"


def build(folder):
    lines = [
        "# CRS v0.5 measured results",
        "",
        "Counts refer to tables, not sample rows. NRMSE is test RMSE divided by population standard deviation. Nonfinite predictions fail both thresholds.",
        "",
        "| Solver and sample | Tables | NRMSE ≤ 0.0001 | R² > 0.999 | Median R² | Invalid tables |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    phys = load(folder, "auto.phys", 198)
    trees = load(folder, "trees.phys", 198)
    first = [
        r for r in phys if r["case"] == "0.0" and r["name"].startswith("feynman_I_")
    ]
    base = load(folder, "base.jsonl", 51)
    extra = load(folder, "extra.jsonl", 51)
    assert (
        [r["name"] for r in first]
        == [r["name"] for r in base]
        == [r["name"] for r in extra]
    )
    for a, b in zip(base, extra):
        assert ("extra_validation" in b) == (a["validation"] > 1e-4)
        assert b["extended"] == (b.get("extra_validation", np.inf) < a["validation"])
        assert b["validation"] == min(
            a["validation"], b.get("extra_validation", np.inf)
        )
        if not b["extended"]:
            assert a["nrmse"] == b["nrmse"]
    for label, rows in [
        ("CRS, I", first),
        ("PySR, I, original", base),
        ("PySR, I, extended", extra),
    ]:
        lines.append("| " + label + " | " + metrics(rows) + " |")
    for level in ["0.0", "0.05"]:
        for label, rows in [("CRS", phys), ("ExtraTrees", trees)]:
            part = [r for r in rows if r["case"] == level]
            assert len(part) == 99
            lines.append(
                f"| {label}, I–III, {float(level):.0%} label noise | "
                + metrics(part)
                + " |"
            )
    lines += [
        "",
        f"Additional PySR runs on {sum('extra_validation' in r for r in extra)} validation misses. Validation selected the new formula on {sum(r['extended'] for r in extra)} tables.",
        "",
        "## UCI grouped splits",
        "",
        "Mean test R² across six group assignments and individual scores for the first assignment. Seed 71 is the only PySR comparison. Energy is simulated.",
        "",
        "| Data | CRS mean | Trees mean | CRS 71 | Trees 71 | PySR 71 |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    comparisons = [
        "## Matched volume I outcomes",
        "",
        "| Rule | CRS only | Extended PySR only | Both | Neither | Exact paired p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for title, passed in [
        ("Strict", lambda x: x <= 1e-4),
        ("R² > 0.999", lambda x: x * x < 0.001),
    ]:
        pairs = [(passed(a["nrmse"]), passed(b["nrmse"])) for a, b in zip(first, extra)]
        w, l, b, n = [
            pairs.count(t)
            for t in [(True, False), (False, True), (True, True), (False, False)]
        ]
        p = min(1, 2 * sum(comb(w + l, i) for i in range(min(w, l) + 1)) / 2 ** (w + l))
        comparisons.append(f"| {title} | {w} | {l} | {b} | {n} | {p:.5f} |")
    comparisons.extend(
        [
            "",
            "The two-sided sign test counts discordant equations. Related equations can violate independence. These are regression benchmarks, not a prospective random sample. No unit metadata was supplied to either method.",
            "",
        ]
    )
    start = lines.index("## UCI grouped splits")
    lines[start:start] = comparisons

    def group(file, n):
        return {
            (r["name"], r["case"]): 1 - r["nrmse"] ** 2 for r in load(folder, file, n)
        }

    a, b, c = group("stable.uci", 24), group("trees.uci", 24), group("pysr.uci", 4)
    for k in c:
        avg = [np.mean([v for j, v in z.items() if j[0] == k[0]]) for z in [a, b]]
        lines.append(
            "| "
            + k[0]
            + " | "
            + " | ".join(f"{v:.4f}" for v in [*avg, a[k], b[k], c[k]])
            + " |"
        )
    lines += [
        "",
        "## Separate transfer checks",
        "",
        "Test R² on 2015 gas turbine measurements or a grouped wine split.",
        "",
        "| Target | CRS | ExtraTrees |",
        "|---|---:|---:|",
    ]
    a, b = group("stable.transfer", 4), group("trees.transfer", 4)
    for k in a:
        lines.append(f"| {k[0]} | {a[k]:.4f} | {b[k]:.4f} |")
    lines += [
        "",
        "## Additional generalization checks",
        "",
        "Six additional group splits (151–156), two chronological tests and one held-out hull test. Values are test R². Previous refers to commit 92e588c.",
        "",
        "| Data | CRS | Previous | ExtraTrees |",
        "|---|---:|---:|---:|",
    ]
    runs = [
        load(folder, file, 29)
        for file in ["follow.stable", "follow.previous", "follow.trees"]
    ]
    keys = [[(r["name"], r["case"], r["test"]) for r in rows] for rows in runs]
    assert keys[0] == keys[1] == keys[2]
    for name in [
        "power",
        "concrete",
        "airfoil",
        "energy",
        "bike",
        "appliances",
        "yacht",
    ]:
        scores = [
            np.mean([1 - r["nrmse"] ** 2 for r in rows if r["name"] == name])
            for rows in runs
        ]
        lines.append(
            "| " + name + " | " + " | ".join(f"{v:.4f}" for v in scores) + " |"
        )
    lines += [
        "",
        "## Offset adaptation on gas turbine data",
        "",
        "The same rule uses 2014 labels for both estimators after model selection. Only 2015 is scored. Direct predictions use the original fitted coefficients.",
        "",
        "| Target | CRS direct | CRS adjusted | ExtraTrees direct | ExtraTrees adjusted |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("CO", "NOX"):
        scores = []
        for rows in (runs[0], runs[2]):
            r = next(r for r in rows if r["name"] == name)
            scores.extend([1 - r["nrmse"] ** 2, 1 - r["adjusted"] ** 2])
        lines.append(
            "| " + name + " | " + " | ".join(f"{v:.4f}" for v in scores) + " |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(
        build(
            Path(sys.argv[1])
            if len(sys.argv) > 1
            else Path(__file__).with_name("records")
        ),
        end="",
    )
