"""Compile cross-channel corrections only when they transfer to two later blocks.

Empirical evidence gate, not a formal certificate of future forecast accuracy.
The execution equivalence is exact up to floating-point rounding for direct forecasts.
"""
import numpy as np
from .wide import PeriodicWide, _clean


class RelationWide(PeriodicWide):
    """A frozen per-target relation plan, selected on disjoint forecast targets.

    Validation >=672 rows: first >=288 for the original model, then two
    >=192-row audit blocks. No fitting or selection uses test targets.
    """
    def __init__(self, period=24, neighbors=6):
        super().__init__(period, neighbors)
        self.core.gram_batch = 8192

    def fit(self, train, validation, mask=None):
        x, v = _clean(train), _clean(validation)
        if x.ndim != 2 or v.ndim != 2 or x.shape[1] != v.shape[1] or len(v) < 672:
            raise ValueError("RelationWide requires >=672 validation rows and matching channels")
        keep = np.ones_like(v, bool) if mask is None else np.asarray(mask, bool)
        if keep.shape != v.shape:
            raise ValueError("invalid validation mask")
        cut = min(max(288, len(v) // 2), len(v) - 384)
        super().fit(x, v[:cut], keep[:cut])
        seq = np.concatenate((x[-336:], v), axis=0)
        mid = (cut + len(v)) // 2
        gains, counts, lead_gains, lead_counts = [], [], [], []
        # Each target occurs once in an audit; aggregation is per channel.
        for lo, hi in ((cut, mid), (mid, len(v))):
            delta = np.zeros((4, x.shape[1]), dtype=np.float64)
            loss = np.zeros_like(delta)
            count = np.zeros((4, x.shape[1]), dtype=np.int64)
            origins = np.arange(lo, hi - 95, 96)
            for start in range(0, len(origins), 4):
                t = origins[start:start+4]
                z = seq[t[:, None] + np.arange(336)]
                y = v[t[:, None] + np.arange(96)]
                m = keep[t[:, None] + np.arange(96)]
                a = super().rollout(z, len(x) + t, coupled=False)
                b = super().rollout(z, len(x) + t, coupled=True)
                e0 = (a.astype('d') - y)**2
                e1 = (b.astype('d') - y)**2
                delta += np.where(m, e0-e1, 0).reshape(len(t),4,24,-1).sum((0, 2))
                loss += np.where(m, e0, 0).reshape(len(t),4,24,-1).sum((0, 2))
                count += m.reshape(len(t),4,24,-1).sum((0, 2))
            gains.append(delta.sum(0) / np.maximum(loss.sum(0), 1e-12))
            counts.append(count.sum(0))
            lead_gains.append(delta / np.maximum(loss, 1e-12))
            lead_counts.append(count)
        self.audit_gain = np.stack(gains)
        self.audit_count = np.stack(counts)
        # Require a positive 0.5% relative improvement in both audit blocks
        # and at least one full horizon of observed targets in each.
        self.relation_gate = ((self.audit_gain > .005) & (self.audit_count >= 96)).all(0)
        if not self.core.links.shape[1]:
            self.relation_gate[:] = False
        self.relation_gate.setflags(write=False)
        self.lead_gain = np.stack(lead_gains)
        self.lead_count = np.stack(lead_counts)
        self.lead_gate = ((self.lead_gain > .005) & (self.lead_count >= 48)).all(0).T.copy()
        if not self.core.links.shape[1]:
            self.lead_gate[:] = False
        self.lead_gate.setflags(write=False)
        self.lead_plan = self.core.compile_leads(self.lead_gate)
        return self

    def rollout(self, history, origins, horizon=96, *, block=96, coupled=True):
        return super().rollout(history, origins, horizon, block=block,
                               coupled=coupled,
                               relation_gate=self.relation_gate if coupled else None)


class LeadRelationWide(RelationWide):
    """Compile the supported relation tiles separately for four lead intervals."""
    def rollout(self, history, origins, horizon=96, *, block=96, coupled=True):
        return PeriodicWide.rollout(self, history, origins, horizon, block=block,
                                    coupled=coupled,
                                    relation_gate=self.lead_plan if coupled else None)
