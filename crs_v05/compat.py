"""Run all original v0.3 experiments in isolation; preserve archived results."""

import sys, shutil, subprocess, tempfile, csv
from pathlib import Path


def run_legacy():
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "crs_v03"
        shutil.copytree(
            root / "crs_v03", run, ignore=shutil.ignore_patterns("__pycache__")
        )
        shutil.copy(root / "prepare_data.py", run)
        # Regenerate everything even when a checkout includes the old CSVs.
        for name in ["prepare_data", "recursive", "blind", "drift", "audit_v03"]:
            subprocess.run([sys.executable, name + ".py"], cwd=run, check=True)

        def rows(name):
            with (run / name).open() as f:
                return list(csv.DictReader(f))

        lp = rows("lp_replay.csv")
        blind = rows("blind_replay.csv")
        joint = [
            r for r in rows("blind_results.csv") if r["method"] == "recursive_joint"
        ]
        assert len(lp) == 4608 and all(r["pass_"] == "True" for r in lp)
        assert len(blind) == 442 and all(
            float(r["violation"]) < 2e-8 and float(r["lp_violation"]) < 2e-8
            for r in blind
        )
        assert len(joint) == 288 and sum(r["cert"] == "True" for r in joint) == 190
        drift = [r for r in rows("drift_results.csv") if r["method"] == "active_union"]
        assert len(drift) == 20 and all(int(r["cert"]) == 36 for r in drift)
        print("v0.3 compatibility passed")


if __name__ == "__main__":
    run_legacy()
