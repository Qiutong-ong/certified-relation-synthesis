"""Failure-driven representation growth with a measured cost gate.

Learning never changes a certified snapshot in place. No statistical claim
about future speed is made. Each decision uses the original dev8 guarantee.
"""

from dataclasses import dataclass
from time import perf_counter
import numpy as np
from .certified_argmax import CertifiedArgmax, DecisionReceipt


@dataclass(frozen=True)
class Adaptation:
    accepted: bool
    reason: str
    old_rank: int
    new_rank: int
    old_seconds: float = 0.0
    new_seconds: float = 0.0
    adaptation_seconds: float = 0.0
    break_even_queries: float = float("inf")
    full_seconds: float = 0.0
    selected_execution: str = "screen"


def _timings(functions, validation):
    samples = [[] for _ in functions]
    for j in range(3):
        for offset in range(len(functions)):
            idx = (j + offset) % len(functions)
            t = perf_counter()
            for x in validation:
                functions[idx](x)
            samples[idx].append((perf_counter() - t) / len(validation))
    return tuple(float(np.median(a)) for a in samples)


class AdaptiveArgmax:
    def __init__(
        self, model, *, max_examples=64, max_rank=32, hard_fraction=0.4, max_attempts=4
    ):
        if not isinstance(model, CertifiedArgmax):
            raise TypeError("expected CertifiedArgmax")
        if (
            type(max_examples) is not int
            or max_examples < 2
            or type(max_rank) is not int
            or not 1 <= max_rank <= 32
            or not 0 < hard_fraction <= 1
            or type(max_attempts) is not int
            or max_attempts < 0
        ):
            raise ValueError("invalid adaptation budget")
        self.model = model
        self.execution = "screen"
        self.max_examples = max_examples
        self.max_rank = min(max_rank, model.d)
        self.hard_fraction = hard_fraction
        self.max_attempts = max_attempts
        self.attempts = 0
        self._examples = []
        self._snapshots = {model.model_id: model}

    def predict(self, x):
        winner, receipt = (
            self.model.predict_full(x)
            if self.execution == "full"
            else self.model.predict(x)
        )
        if (
            self.attempts < self.max_attempts
            and self.rank < self.max_rank
            and len(self._examples) < self.max_examples
            and receipt.evaluated_rows >= self.hard_fraction * receipt.total_rows
        ):
            self._examples.append(self.model._input(x))
        return winner, receipt

    @property
    def rank(self):
        return 0 if self.model.basis is None else self.model.basis.shape[1]

    @property
    def pending(self):
        return len(self._examples)

    def verify_receipt(self, x, winner, receipt):
        if not isinstance(receipt, DecisionReceipt):
            return False
        m = self._snapshots.get(receipt.obligation.reference)
        return m is not None and m.verify_receipt(x, winner, receipt)

    def adapt(self, validation, *, horizon, add_rank=2, min_gain=0.10):
        """Try one update using earlier failures and a separate validation panel.

        horizon is the caller's expected number of future single queries.
        Accept only if measured savings cover this update and validation.
        No promised future speed; keep old model if evidence is insufficient.
        """
        if (
            type(horizon) is not int
            or horizon < 0
            or type(add_rank) is not int
            or add_rank < 1
            or not 0 <= min_gain < 1
        ):
            raise ValueError("invalid adaptation request")
        start = perf_counter()
        old = self.model
        r = self.rank
        v = np.asarray(validation, dtype="f")
        if v.ndim != 2 or v.shape[1] != old.d or len(v) < 4 or not np.isfinite(v).all():
            raise ValueError("need >=4 finite separate validation queries")
        if (
            self.pending < 2
            or r >= self.max_rank
            or self.attempts >= self.max_attempts
            or horizon == 0
        ):
            return Adaptation(False, "budget or evidence insufficient", r, r)
        p = np.asarray(self._examples, dtype="d")
        # Exact overlap is not independence, but reject obvious reuse.
        if {x.tobytes() for x in p.astype("f")} & {x.tobytes() for x in v}:
            raise ValueError("validation overlaps learning observations")
        self.attempts += 1
        self._examples.clear()
        d = p - old.anchor
        if r:
            q = np.linalg.qr(old.basis, mode="reduced")[0]
            d -= (d @ q) @ q.T
        _, s, z = np.linalg.svd(d, full_matrices=False)
        k = min(
            add_rank,
            self.max_rank - r,
            int(np.count_nonzero(s > max(1e-12, s[0] * 1e-8))),
        )
        candidate = old.extend_basis(z[:k].T) if k else None
        incumbent = old.predict_full if self.execution == "full" else old.predict
        # Select a path on one subset and confirm its gain on unseen positions.
        # Evenly spaced validation indices preserve coverage of ordered panels.
        positions = np.linspace(0, len(v) - 1, min(16, len(v)), dtype=int)
        pilot = v[positions[::2]]
        confirm = v[positions[1::2]]
        options = (
            incumbent,
            candidate.predict if candidate is not None else incumbent,
            old.predict_full,
        )
        timings = _timings(options, pilot)
        selected = 1 if k and timings[1] < timings[2] else 2
        a, b, f = timings
        delta = a - timings[selected]
        if delta > 0 and delta >= min_gain * a:
            tested = _timings(options, confirm)
            delta = min(delta, tested[0] - tested[selected])
            if tested[0] * min_gain > tested[0] - tested[selected]:
                delta = 0.0
            a, b, f = (
                float((before + after) / 2)
                for before, after in zip(timings, tested, strict=True)
            )
            if delta > 0:
                expected = [i for i, _ in old.predict_full_batch(confirm)]
                if [options[selected](x)[0] for x in confirm] != expected:
                    raise ArithmeticError(
                        "validation decision mismatch; update rejected"
                    )
        cost = perf_counter() - start
        breakeven = cost / delta if delta > 0 else float("inf")
        ok = delta > 0 and breakeven <= horizon
        selected = "screen" if selected == 1 else "full"
        if ok:
            if selected == "screen":
                self.model = candidate
                self._snapshots[candidate.model_id] = candidate
            self.execution = selected
        return Adaptation(
            ok,
            "measured cost gate passed" if ok else "measured cost gate rejected",
            r,
            r + k,
            a,
            b,
            cost,
            breakeven,
            f,
            self.execution,
        )
