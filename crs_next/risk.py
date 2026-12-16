"""Budgeted batch routing and independent fixed-policy audit for binary classifiers."""

import numpy as np
from scipy.stats import beta


def inputs(p, g, y=None):
    p, g = np.asarray(p, float), np.asarray(g)
    if (
        p.ndim != 1
        or g.shape != p.shape
        or not len(p)
        or not np.all((p >= 0) & (p <= 1))
        or g.dtype.kind not in "iu"
    ):
        raise ValueError("need finite binary probabilities and integer group ids")
    if y is not None and (np.shape(y) != p.shape or not np.isin(y, [0, 1]).all()):
        raise ValueError("invalid binary labels")
    return np.minimum(p, 1 - p), g


class Router:
    def __init__(self, p, g, y):
        e, g = inputs(p, g, y)
        miss = (np.asarray(p) >= 0.5) != np.asarray(y)
        self.curves = {}
        for k in np.unique(g):
            i = np.where(g == k)[0]
            if len(i) < 50:
                raise ValueError("insufficient calibration")
            blocks = np.array_split(i[np.argsort(e[i])], min(24, len(i) // 50))
            # Estimate local correction to the classifier's expected error.
            self.curves[k] = np.array(
                [(e[b].mean(), (miss[b] - e[b]).sum() / (len(b) + 40)) for b in blocks]
            ).T

    def route(self, p, g, coverage=0.8, floor=0.6, mode="balanced"):
        e, g = inputs(p, g)
        if not 0 <= floor <= coverage <= 1 or mode not in (
            "balanced",
            "prefix",
            "quota",
            "pooled",
            "raw",
        ):
            raise ValueError("invalid policy")
        rows = []
        for k in np.unique(g):
            if k not in self.curves:
                raise ValueError("uncalibrated group")
            i = np.flatnonzero(g == k)
            i = i[np.argsort(e[i], kind="stable")]
            q = e[i]
            r = np.clip(q + np.interp(q, *self.curves[k]), 0, 1)
            n = np.arange(1, len(i) + 1)
            # Rank extensions by their worst prefix debt. Never skip a predecessor.
            # Charge a marginal-error penalty when an easy group approaches saturation.
            blend = 0.7 * q + 0.3 * r
            priority = {
                "balanced": np.cumsum(blend) / n + 0.055 * blend,
                "prefix": np.cumsum(r) / n,
                "raw": np.cumsum(q) / n,
                "quota": n / len(i),
                "pooled": r,
            }[mode]
            rows.append(
                (i, n <= np.ceil(floor * len(i)), np.maximum.accumulate(priority), q)
            )
        i, m, d, q = map(np.concatenate, zip(*rows))
        left = int(np.ceil(coverage * len(g))) - m.sum()
        if left < 0:
            raise ValueError("integer floor infeasible")
        order = np.lexsort((q, d))
        mask = np.zeros(len(g), bool)
        mask[i[m]] = True
        mask[i[order[~m[order]][:left]]] = True
        return mask


def certify(p, g, y, thresholds, limit, alpha=0.05):
    """Independent iid audit of pre-frozen group thresholds, never batch quotas."""
    e, g = inputs(p, g, y)
    if (
        not thresholds
        or set(g) - thresholds.keys()
        or not 0 < alpha < 1
        or not 0 <= limit < 1
        or any(not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) for k in thresholds)
        or any(not 0 <= t <= 0.5 for t in thresholds.values())
    ):
        raise ValueError("invalid audit")
    miss = (np.asarray(p) >= 0.5) != np.asarray(y)
    upper = {}
    for k, t in thresholds.items():
        a = (g == k) & (e <= t)
        n, j = a.sum(), miss[a].sum()
        upper[k] = (
            float(beta.isf(alpha / len(thresholds), j + 1, n - j)) if j < n else 1.0
        )
    upper = {k: v if np.isfinite(v) and 0 <= v <= 1 else 1.0 for k, v in upper.items()}
    return upper, max(upper.values()) <= limit


class FrozenGate:
    """Lock thresholds before the audit. Bind to one fitted model and group schema."""

    def __init__(self, router, p, g, model_id):
        e, g = inputs(p, g)
        if not model_id or set(g) != router.curves.keys():
            raise ValueError("incomplete calibration or missing identifier")
        m = router.route(p, g)
        self._levels = tuple((k, float(e[m & (g == k)].max())) for k in np.unique(g))
        self._reference = np.array(p, float, copy=True)
        self._model_id = model_id
        self._audited = False
        self._passed = False

    def audit(self, p, g, y, limit=0.15, alpha=0.05):
        if self._audited:
            raise RuntimeError("audit already consumed")
        self._audited = True
        upper, self._passed = certify(p, g, y, dict(self._levels), limit, alpha)
        return upper, self._passed

    def apply(self, p, g, model_id):
        from scipy.stats import ks_2samp

        e, g = inputs(p, g)
        levels = dict(self._levels)
        reasons = []
        if model_id != self._model_id:
            reasons.append("model")
        if set(g) - levels.keys():
            reasons.append("group")
        if not self._passed:
            reasons.append("audit")
        # Diagnostic only. Label shift can escape a score distribution check.
        pvalue = ks_2samp(self._reference, p, method="asymp").pvalue
        if not np.isfinite(pvalue) or pvalue < 0.001:
            reasons.append("shift")
        if reasons:
            return np.zeros(len(g), bool), reasons
        return e <= np.array([levels[k] for k in g]), []


class LadderGate(FrozenGate):
    """One-shot fixed-sequence tests per group, with a common risk ceiling."""

    def __init__(self, p, g, model_id, *, shared=False):
        e, g = inputs(p, g)
        if not model_id:
            raise ValueError("missing identifier")
        self._reference = np.array(p, float, copy=True)
        self._model_id = model_id
        self._passed = self._audited = False
        self._levels = ()
        self._shared = shared
        self._steps = {}
        for k in np.unique(g):
            if (g == k).sum() < 50:
                raise ValueError("insufficient calibration")
            values = e if shared else e[g == k]
            self._steps[k] = np.quantile(
                values, np.arange(40, 101, 5) / 100, method="higher"
            )

    def audit(self, p, g, y, limit=0.15, alpha=0.05):
        if self._audited:
            raise RuntimeError("audit already consumed")
        self._audited = True
        e, g = inputs(p, g, y)
        if set(g) != self._steps.keys() or not 0 < alpha < 1 or not 0 <= limit < 1:
            raise ValueError("incomplete audit")
        miss = (np.asarray(p) >= 0.5) != np.asarray(y)
        self.trace = {}
        idx = {}
        for k, steps in self._steps.items():
            idx[k] = -1
            self.trace[k] = []
            for j, t in enumerate(steps):
                a = (g == k) & (e <= t)
                n, b = int(a.sum()), int(miss[a].sum())
                upper = (
                    float(beta.isf(alpha / len(self._steps), b + 1, n - b))
                    if b < n
                    else 1.0
                )
                if not np.isfinite(upper) or not 0 <= upper <= 1:
                    upper = 1.0
                self.trace[k].append((float(t), n, b, upper))
                # Stop at first failure. Do not search later levels after a failure.
                if upper > limit:
                    break
                idx[k] = j
        if self._shared:
            idx = dict.fromkeys(idx, min(idx.values()))
        self._levels = tuple(
            (k, float(self._steps[k][max(0, j)])) for k, j in idx.items()
        )
        self._passed = min(idx.values()) >= 0
        return idx, self._passed
