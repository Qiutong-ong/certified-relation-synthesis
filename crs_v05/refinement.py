"""Counterexample refinement of empirical expression classes.

A short fingerprint is a routing hint, never an equality certificate. Within
one bucket, retain representatives separated by an observed witness. This
index is local to a search panel; it makes no out-of-panel guarantee.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Distinction:
    representative: int
    new_index: int
    witness: int
    gap: float


class RefinementIndex:
    def __init__(self, tolerance=1e-8):
        self.tolerance = tolerance
        self.buckets = {}
        self.witnesses = []
        self.collisions = 0
        self.merged = 0
        self._normalized = {}
        self.last_match = None

    @staticmethod
    def normalized(z, n, *, mean=None, scale=None):
        x = z[:n]
        a = (z - (x.mean() if mean is None else mean)) / (
            x.std() if scale is None else scale
        )
        head = a[:12]
        sign = np.sign(head[np.argmax(abs(head))])
        if not sign:
            sign = np.sign(a[np.argmax(abs(a))])
        return a * sign

    def _remember(self, index, normalized):
        # Limit the cache to 8 MiB even when the search panel is large.
        limit = min(128, (8 << 20) // normalized.nbytes)
        if limit:
            if len(self._normalized) >= limit:
                del self._normalized[next(iter(self._normalized))]
            self._normalized[index] = normalized

    def admit(self, key, z, n, values, *, mean=None, scale=None):
        self.last_match = None
        bucket = self.buckets.setdefault(key, [])
        if not bucket:
            bucket.append(len(values))
            return True
        self.collisions += 1
        a = self.normalized(z, n, mean=mean, scale=scale)
        witnesses = []
        for j in bucket:
            b = self._normalized.get(j)
            if b is None:
                b = self.normalized(values[j], n)
                self._remember(j, b)
            delta = abs(a - b)
            p = int(delta.argmax())
            if delta[p] <= self.tolerance:
                self.merged += 1
                self.last_match = j
                return False
            witnesses.append(Distinction(j, len(values), p, float(delta[p])))
        # These are observed counterexamples, not exact global identities.
        self.witnesses.extend(witnesses)
        self._remember(len(values), a)
        bucket.append(len(values))
        return True
