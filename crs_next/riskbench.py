import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from .risk import FrozenGate, LadderGate, Router, certify


def read(k, name):
    data = Path(f"../riskdata/{k}.zip").read_bytes()
    print(k, hashlib.sha256(data).hexdigest(), flush=True)
    return BytesIO(ZipFile(BytesIO(data)).read(name))


def tables():
    a = pd.concat(
        [
            pd.read_csv(
                read(2, "adult." + f), header=None, skipinitialspace=True, comment="|"
            )
            for f in ["data", "test"]
        ],
        ignore_index=True,
    )
    yield "adult", a.drop(columns=[0, 14]), a[14].str.startswith(">"), a[0]
    a = pd.read_csv(
        BytesIO(ZipFile(read(222, "bank.zip")).read("bank-full.csv")), sep=";"
    )
    yield "bank", a.drop(columns=["age", "duration", "y"]), a.y == "yes", a.age
    a = pd.read_excel(read(350, "default of credit card clients.xls"), header=1)
    yield "default", a.iloc[:, 1:-1].drop(columns="AGE"), a.iloc[:, -1] == 1, a.AGE
    a = pd.read_csv(read(159, "magic04.data"), header=None)
    yield "magic", a.iloc[:, 1:-1], a[10] == "h", a[0]


def run(pilot=False, shift=False, dev=False):
    rows = []
    gates = []
    ladder = []
    for name, x, y, s in tables():
        if shift and name not in ["adult", "bank"]:
            continue
        y = y.to_numpy().astype(int)
        for seed in (
            [903]
            if shift
            else range(10)
            if pilot
            else range(101, 111)
            if dev
            else range(501, 511)
        ):
            a, b, c, t = np.split(
                np.random.default_rng(seed).permutation(len(y)),
                (np.array([0.55, 0.70, 0.80]) * len(y)).astype(int),
            )
            if shift:
                cut = 32561 if name == "adult" else int(0.8 * len(y))
                pool = np.arange(cut)
                if name == "adult":
                    np.random.default_rng(seed).shuffle(pool)
                a, b, c = np.split(pool, [int(0.6875 * cut), int(0.875 * cut)])
                t = np.arange(cut, len(y))
            g = np.searchsorted(np.quantile(s.iloc[a], [1 / 3, 2 / 3]), s)
            X = pd.get_dummies(x.iloc[a]).astype(float)
            X.columns = X.columns.astype(str)
            model = LGBMClassifier(
                n_estimators=160,
                num_leaves=24,
                learning_rate=0.05,
                random_state=seed,
                n_jobs=1,
                verbosity=-1,
            ).fit(X, y[a])

            def predict(i, x=x, X=X, model=model):
                z = pd.get_dummies(x.iloc[i])
                z.columns = z.columns.astype(str)
                return model.predict_proba(z.reindex(columns=X.columns, fill_value=0))[
                    :, 1
                ]

            p = predict(b)
            router = Router(p, g[b], y[b])
            primary = "prefix" if pilot else "balanced"
            keep = router.route(p, g[b], mode=primary)
            limits = {
                k: np.minimum(p, 1 - p)[keep & (g[b] == k)].max() for k in range(3)
            }
            u, _ = certify(predict(c), g[c], y[c], limits, 0.15)
            pt = predict(t)
            if not pilot:
                key = f"{name}/{seed}"
                gate = FrozenGate(router, p, g[b], key)
                upper, passed = gate.audit(predict(c), g[c], y[c])
                assert upper == u
                accept, reasons = gate.apply(pt, g[t], key)
                misses = (pt >= 0.5) != y[t]
                for policy in ["fixed", "shared", "group"]:
                    if policy == "fixed":
                        take, why = accept, reasons
                    else:
                        candidate = LadderGate(p, g[b], key, shared=policy == "shared")
                        candidate.audit(predict(c), g[c], y[c])
                        take, why = candidate.apply(pt, g[t], key)
                    masks = [g[t] == k for k in range(3)]
                    rates = [
                        misses[h & take].mean() if (h & take).any() else np.nan
                        for h in masks
                    ]
                    ladder.append(
                        [
                            name,
                            seed,
                            policy,
                            "+".join(why) or "open",
                            take.mean(),
                            min(take[h].mean() for h in masks),
                            misses[take].mean() if take.any() else np.nan,
                            np.max(rates),
                            *rates,
                        ]
                    )
                gates.append(
                    [
                        name,
                        seed,
                        max(upper.values()),
                        passed,
                        "+".join(reasons) or "open",
                        accept.mean(),
                        misses[accept].mean() if accept.any() else None,
                    ]
                )
            err = (pt >= 0.5) != y[t]

            def features(i, prob, x=x, X=X, g=g):
                z = pd.get_dummies(x.iloc[i])
                z.columns = z.columns.astype(str)
                return np.column_stack(
                    (
                        z.reindex(columns=X.columns, fill_value=0),
                        prob,
                        abs(prob - 0.5),
                        g[i],
                    )
                ).astype(float)

            est = LGBMClassifier(
                n_estimators=80,
                num_leaves=12,
                learning_rate=0.05,
                random_state=seed,
                n_jobs=1,
                verbosity=-1,
            )
            est.fit(features(b, p), (p >= 0.5) != y[b])
            pe = est.booster_.predict(features(t, pt), num_threads=1)
            modes = ["quota", "pooled", "raw", "prefix", "confidence"]
            for mode in modes + ([] if pilot else ["balanced", "error_model"]):
                if mode in ("confidence", "error_model"):
                    m = np.zeros(len(t), bool)
                    m[
                        np.argsort(abs(pt - 0.5) if mode == "confidence" else -pe)[
                            ::-1
                        ][: int(np.ceil(0.8 * len(t)))]
                    ] = True
                else:
                    m = router.route(pt, g[t], mode=mode)
                groups = [g[t] == k for k in range(3)]
                risks = [err[m & h].mean() for h in groups]
                cov = [m[h].mean() for h in groups]
                rows.append(
                    [
                        name,
                        seed,
                        mode,
                        max(risks),
                        err[m].mean(),
                        min(cov),
                        *risks,
                        *cov,
                        max(u.values()) if mode == primary else None,
                    ]
                )
        print(name, flush=True)
    if dev:
        pd.DataFrame(
            ladder,
            columns=[
                "table",
                "seed",
                "policy",
                "status",
                "coverage",
                "floor",
                "error",
                "worst",
                "r0",
                "r1",
                "r2",
            ],
        ).to_csv("results/ladder_dev.csv", index=False)
        return
    d = pd.DataFrame(
        rows,
        columns=[
            "table",
            "seed",
            "mode",
            "worst",
            "overall",
            "floor",
            "r0",
            "r1",
            "r2",
            "c0",
            "c1",
            "c2",
            "fixed_upper",
        ],
    )
    d.to_csv(
        "results/shift.csv"
        if shift
        else "results/pilot.csv"
        if pilot
        else "results/risk.csv",
        index=False,
    )
    if not pilot:
        pd.DataFrame(
            ladder,
            columns=[
                "table",
                "seed",
                "policy",
                "status",
                "coverage",
                "floor",
                "error",
                "worst",
                "r0",
                "r1",
                "r2",
            ],
        ).to_csv(
            "results/ladder_shift.csv" if shift else "results/ladder.csv", index=False
        )
        pd.DataFrame(
            gates,
            columns=["table", "seed", "upper", "passed", "status", "coverage", "error"],
        ).to_csv("results/gate_shift.csv" if shift else "results/gate.csv", index=False)
    print(d.groupby("mode").mean(numeric_only=True).iloc[:, :4])


if __name__ == "__main__":
    run()
