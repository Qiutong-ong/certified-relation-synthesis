"""Forecast from the last 336 recorded frames. Write per-origin metrics, never raw values."""

import csv
import resource
import sys
from time import perf_counter

import numpy as np

from .realdata import panel

L = 336
H = 96


def history(x, t):
    return x[np.asarray(t)[:, None] - np.arange(L, 0, -1)]


def outcome(x, t):
    return x[np.asarray(t)[:, None] + np.arange(H)]


def tree_features(hist, t, h, j, p):
    # Hist is indexed [origin, negative lag, channel]. Query times are offsets 0..95.
    index = np.arange(len(t))

    def at(lag):
        return hist[index, -lag, j]

    phase = 2 * np.pi * (t + h) / p
    f = [h, np.sin(phase), np.cos(phase), np.sin(phase / 7), np.cos(phase / 7)]
    f.extend(at(i) for i in [1, 2, 3, 4, 6, 12, 24, 48, p, p + 1, min(2 * p, L)])
    f.extend([at(1) - at(2), at(1) - at(p + 1)])
    lag = p - h % p
    for q in range(min(8, L // p)):
        f.append(at(lag + q * p))
    if 7 * p <= L:
        f.extend([at(7 * p - h), at(14 * p - h)])
    f.extend([at(np.minimum(lag + p - 1, L)), at(lag + 1)])
    return np.column_stack(f).astype("f")


def train_tree(x, a, p, mask):
    from lightgbm import LGBMRegressor

    rng = np.random.default_rng(2026)
    t = rng.integers(L, a - H + 1, 400000)
    j = rng.integers(0, x.shape[1], len(t))
    h = rng.integers(0, H, len(t))
    hist = np.lib.stride_tricks.sliding_window_view(x, L, axis=0).swapaxes(1, 2)

    # Use an indexed view to avoid materializing the full training windows.
    class View:
        def __getitem__(self, key):
            b, l, c = key
            return hist[t[b] - L, l, c]

    take = mask[t + h, j]
    model = LGBMRegressor(
        n_estimators=160,
        num_leaves=31,
        learning_rate=0.06,
        random_state=123,
        verbosity=-1,
        n_jobs=1,
    )
    model.fit(tree_features(View(), t, h, j, p)[take], x[t + h, j][take])

    def predict(z, origins):
        shape = (len(z), H, x.shape[1])
        b, h, j = np.indices(shape).reshape(3, -1)

        class Batch:
            def __getitem__(self, key):
                i, l, c = key
                return z[b[i], l, c]

        f = tree_features(Batch(), origins[b], h, j, p)
        return model.booster_.predict(f, num_threads=1).reshape(shape).astype("f")

    return predict


def linear(x, a, valid, mask, center, decompose=False):
    rng = np.random.default_rng(2026)
    t = rng.integers(L, a - H + 1, 100000)
    j = rng.integers(0, x.shape[1], len(t))
    z = x[t[:, None] - np.arange(L, 0, -1), j[:, None]]
    y = x[t[:, None] + np.arange(H), j[:, None]]
    if center:
        y -= z[:, -1:]
        z -= z[:, -1:].copy()
    gram = z.T @ z
    rhs = z.T @ y
    penalty = np.eye(L)
    if decompose:
        # Shared DLinear map y=XMW1+X(I-M)W2. Eliminate redundant parameters
        # analytically under equal L2 penalties on W1 and W2.
        smooth = np.zeros((L, L))
        for k in range(-12, 13):
            smooth[np.clip(np.arange(L) + k, 0, L - 1), np.arange(L)] += 1 / 25
        rest = np.eye(L) - smooth
        penalty = np.linalg.inv(smooth @ smooth.T + rest @ rest.T)
    candidates = [
        np.linalg.solve(gram + lam * len(t) * penalty, rhs).astype("f")
        for lam in [0.0001, 0.01, 0.1]
    ]

    def predict(z, t, w):
        a = z.transpose(0, 2, 1).reshape(-1, L)
        result = (a - a[:, -1:]) @ w + a[:, -1:] if center else a @ w
        return result.reshape(len(z), x.shape[1], H).transpose(0, 2, 1)

    t = valid[::4]
    target = outcome(x, t)
    keep = outcome(mask, t)
    inputs = history(x, t)
    best = min(
        candidates, key=lambda w: np.mean(((predict(inputs, t, w) - target)[keep]) ** 2)
    )
    return lambda z, t: predict(z, t, best)


def predictor(method, x, mask, p, a, valid, cal):
    if method in ("calendar_ridge", "weekly_ridge"):
        from .wide import PeriodicWide

        if method == "calendar_ridge":
            model = PeriodicWide(p)
            model.fit_calendar(x[:a])
            table, scale = model.calendar, model.scale
        else:
            span = 7 * p
            table = x[: a // span * span].reshape(-1, span, x.shape[1]).mean(0)
            scale = np.maximum(0.08, (x[:a] - table[np.arange(a) % span]).std(0))
        residual = (x - table[np.arange(len(x)) % len(table)]) / scale
        fitted = linear(residual, a, valid, mask, False)

        def fn(z, t):
            z0 = (z - table[(t[:, None] + np.arange(-L, 0)) % len(table)]) / scale
            return (
                fitted(z0, t) * scale + table[(t[:, None] + np.arange(H)) % len(table)]
            )
    elif method == "tree":
        fn = train_tree(x, a, p, mask)
    elif method in ("ridge", "nlinear", "dlinear"):
        fn = linear(x, a, valid, mask, method == "nlinear", method == "dlinear")
    elif method in ("day", "week", "last"):
        k = {"day": p, "week": min(L, 7 * p), "last": 1}[method]
        fn = lambda z, t: z[:, np.arange(H) % k - k]
    elif method in ("phase", "phase_loop", "phase_local", "phase_lead", "phase_coarse"):
        from .wide import PeriodicWide
        from .relation import LeadRelationWide, RelationWide

        cls = {"phase_lead": LeadRelationWide, "phase_coarse": RelationWide}.get(method, PeriodicWide)
        model = cls(p).fit(x[:a], x[a : cal[0]], mask[a : cal[0]])
        fn = lambda z, t: model.rollout(
            z,
            t,
            block=24 if method == "phase_loop" else H,
            coupled=method != "phase_local",
        )
    elif method in ("wide", "local", "recursive", "panel", "isolated", "loop"):
        from .wide import Wide

        model = Wide(p).fit(x[:a], x[a : cal[0]], mask[a : cal[0]])
        fn = lambda z, t: model.rollout(
            z,
            H,
            block=24 if method in ("recursive", "loop") else H,
            coupled=method not in ("local", "isolated"),
            adaptive=method in ("panel", "isolated", "loop"),
        )
    else:
        raise ValueError(method)
    return fn


def run(name, method):
    x, mask, p, a, (valid, cal, test) = panel(name)
    now = perf_counter()
    fn = predictor(method, x, mask, p, a, valid, cal)
    train_s = perf_counter() - now
    with open(f"results/real/{name}_{method}.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            ["panel", "method", "part", "origin", "horizon", "observed", "mse", "mae"]
        )
        predict_s = 0
        for label, ts in [("cal", cal), ("test", test)]:
            for start in range(0, len(ts), 4):
                t = ts[start : start + 4]
                inputs = history(x, t)
                tic = perf_counter()
                pred = fn(inputs, t)
                if label == "test":
                    predict_s += perf_counter() - tic
                diff = pred - outcome(x, t)
                assert np.isfinite(diff).all()
                keep = outcome(mask, t)
                for i, origin in enumerate(t):
                    for h in [1, 24, 48, 96]:
                        err = diff[i, :h][keep[i, :h]].astype(float)
                        w.writerow(
                            [
                                name,
                                method,
                                label,
                                origin,
                                h,
                                len(err),
                                np.mean(err**2),
                                np.mean(abs(err)),
                            ]
                        )
    with open(f"results/real/{name}_{method}.time", "w") as f:
        print(
            name,
            method,
            train_s,
            predict_s,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            file=f,
        )
    print(name, method, train_s, predict_s, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
