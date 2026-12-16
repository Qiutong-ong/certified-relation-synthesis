"""Anchor transport of affine decision obligations. Exact real float32 dot argmax.

Bounded binary64 screening and a binary32/binary64 precision cascade are used.
Ambiguous scores are compared as exact dyadic integers with first-index ties.
The reference is argmax of the real dot products of the supplied float32 values.
"""

from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .certificate import Evidence, Obligation
from .certified_wide import frozen, ASSUMPTIONS, SealedSnapshot


@dataclass(frozen=True)
class DecisionReceipt:
    obligation: Obligation
    evaluated_rows: int
    total_rows: int
    rational_rows: int
    winner: int


def _dyadic(bits):
    """Exact integer units of 2**-149 for a finite binary32 bit pattern."""
    bits = int(bits)
    exp = (bits >> 23) & 255
    mant = bits & 0x7FFFFF
    v = ((mant | 0x800000) << (exp - 1)) if exp else mant
    return -v if bits >> 31 else v


def _quotient(w):
    """Subtract a shared row offset only in columns with exact FP32 differences.

    TwoSum checks the real subtraction in binary64; conversion back to FP32
    must also be exact. A failed column retains its original weights.
    """
    out = np.empty_like(w)
    gauge = np.zeros(w.shape[1], dtype="f")
    for j in range(0, w.shape[1], 32):
        a = w[:, j : j + 32].astype("d")
        c = ((a.min(0) + a.max(0)) * 0.5).astype("f").astype("d")
        b = -c
        z = a + b
        t = z - a
        err = (a - (z - t)) + (b - t)  # error-free TwoSum, no overflow in binary64
        with np.errstate(over="ignore"):
            z32 = z.astype("f")
        ok = ((err == 0) & (z32.astype("d") == z)).all(0)
        # Only keep shifts that reduce the total coordinate L1 envelope.
        ok &= np.abs(z).sum(0) < np.abs(a).sum(0)
        out[:, j : j + 32] = np.where(ok, z32, a).astype("f")
        gauge[j : j + 32] = np.where(ok, c, 0).astype("f")
    return out, gauge


class CertifiedArgmax(SealedSnapshot):
    def __init__(self, weights, anchor, *, block=64, basis=None, quotient=True):
        w = np.asarray(weights, dtype="f")
        a = np.asarray(anchor, dtype="f")
        if (
            w.ndim != 2
            or not w.size
            or a.shape != (w.shape[1],)
            or w.shape[1] > 100000
            or type(block) is not int
            or block < 1
            or not np.isfinite(w).all()
            or not np.isfinite(a).all()
        ):
            raise ValueError("invalid affine operator")
        if type(quotient) is not bool:
            raise ValueError("quotient must be boolean")
        dig = sha256(b"ROC-argmax-v2")
        dig.update(str(w.shape).encode())
        dig.update(w.tobytes())
        dig.update(a.tobytes())
        dig.update(str(block).encode())
        if quotient:
            w, gauge = _quotient(w)
        else:
            gauge = np.zeros(w.shape[1], dtype="f")
        self.gauge = frozen(gauge)
        dig.update(gauge.tobytes())
        self.w = frozen(w)
        self.anchor = frozen(a.astype("d"))
        self.block = block
        self.n, self.d = self.w.shape
        self.e = 32 * (self.d + 32) * np.finfo("d").eps
        # float32 products are exact in float64; the L1 envelope also bounds
        # all finite intermediate magnitudes. No float64 overflow for inputs.
        self.e32 = 4 * (self.d + 2) * np.finfo("f").eps
        self.row_norm = frozen(np.abs(self.w).sum(1, dtype="d") * (1 + self.e))
        # Build binary64 relations in bounded row tiles; retain only FP32 weights.
        v = np.empty(self.n, dtype="d")
        for j in range(0, self.n, 1024):
            v[j : j + 1024] = self.w[j : j + 1024].astype("d") @ self.anchor
        error = self.e * self.row_norm * np.max(abs(self.anchor))
        self.upper_anchor = frozen(np.nextafter(v + error, np.inf))
        self.starts = frozen(np.arange(0, self.n, block))
        self.block_anchor = frozen(np.maximum.reduceat(self.upper_anchor, self.starts))
        self.block_norm = frozen(np.maximum.reduceat(self.row_norm, self.starts))
        self.first = int(np.argmax(v))
        self.anchor_score = frozen(v)
        if basis is None:
            self.basis = self.projected = None
        else:
            b = np.asarray(basis, dtype="f")
            if (
                b.ndim != 2
                or b.shape[0] != self.d
                or not 1 <= b.shape[1] <= min(self.d, 32)
                or not np.isfinite(b).all()
                or np.max(abs(b)) > 1
            ):
                raise ValueError("basis must be finite d x rank (rank<=32), abs<=1")
            self.basis = frozen(b.astype("d"))
            projected = np.empty((self.n, b.shape[1]), dtype="d")
            for j in range(0, self.n, 1024):
                projected[j : j + 1024] = self.w[j : j + 1024].astype("d") @ self.basis
            self.projected = frozen(projected)
        if self.basis is not None:
            dig.update(str(self.basis.shape).encode())
            dig.update(self.basis.tobytes())
        self.model_id = dig.hexdigest()
        self._seal()

    @classmethod
    def from_queries(cls, weights, queries, *, rank=8, block=64, quotient=True):
        q = np.asarray(queries, dtype="f")
        if (
            q.ndim != 2
            or not np.isfinite(q).all()
            or type(rank) is not int
            or not 1 <= rank <= min(32, q.shape[1], len(q) - 1)
        ):
            raise ValueError("invalid historical query panel or rank")
        a = q.mean(0, dtype="d").astype("f")
        _, _, v = np.linalg.svd(q.astype("d") - a, full_matrices=False)
        return cls(weights, a, block=block, basis=v[:rank].T, quotient=quotient)

    def extend_basis(self, directions):
        """New immutable snapshot, sharing certified weight/anchor arrays.

        Only new columns of W B are computed. Arbitrary bounded directions
        are allowed: the existing query certificate pays for the actual
        reconstruction error. Original snapshot and receipts remain valid.
        """
        b = np.asarray(directions, dtype="f")
        old = 0 if self.basis is None else self.basis.shape[1]
        if (
            b.ndim != 2
            or b.shape[0] != self.d
            or b.shape[1] < 1
            or old + b.shape[1] > min(32, self.d)
            or not np.isfinite(b).all()
            or np.max(abs(b)) > 1
        ):
            raise ValueError("invalid basis extension")
        b = b.astype("d")
        projected = np.empty((self.n, b.shape[1]), dtype="d")
        for j in range(0, self.n, 1024):
            projected[j : j + 1024] = self.w[j : j + 1024].astype("d") @ b
        result = object.__new__(CertifiedArgmax)
        for k, v in vars(self).items():
            if k != "_sealed":
                object.__setattr__(result, k, v)
        result.basis = frozen(b if old == 0 else np.column_stack((self.basis, b)))
        result.projected = frozen(
            projected if old == 0 else np.column_stack((self.projected, projected))
        )
        dig = sha256(b"ROC-argmax-extension-v1")
        dig.update(self.model_id.encode())
        dig.update(str(b.shape).encode())
        dig.update(b.tobytes())
        result.model_id = dig.hexdigest()
        result._seal()
        return result

    def _exact(self, x, rows):
        # Products share scale 2**-298. Compare Python integers directly.
        xi = [_dyadic(v) for v in x.astype("f").view("uint32")]
        nz = [(j, v) for j, v in enumerate(xi) if v]
        if not nz:
            return int(rows.min())

        def score(i):
            bits = self.w[i].view("uint32")
            return sum(_dyadic(bits[j]) * v for j, v in nz)

        return max(map(int, rows), key=lambda i: (score(i), -i))

    @staticmethod
    def _possible(rows, values, error):
        upper = np.nextafter(values + error, np.inf)
        lower = np.nextafter(values - error, -np.inf)
        return rows[upper >= lower.max()]

    def _choose(self, x, rows):
        """Precision cascade: FP32 -> FP64 -> exact dyadic integers.

        FP32 is used only if the magnitude envelope rules out overflow. Bounds
        include an absolute underflow allowance for gradual underflow.
        """
        mx = float(np.max(abs(x)))
        if mx == 0:
            return int(rows.min()), 0
        norm = self.row_norm[rows]
        magnitude = norm * mx
        # FP32 full scan saves bandwidth; small candidate sets use FP64 directly.
        if len(rows) >= 128 and magnitude.max() < np.finfo("f").max / 4:
            values = (self.w if len(rows) == self.n else self.w[rows]) @ x.astype("f")
            error = np.nextafter(
                self.e32 * magnitude + 4 * (self.d + 2) * np.finfo("f").tiny, np.inf
            )
            if np.isfinite(values).all():
                rows = self._possible(rows, values.astype("d"), error)
                if len(rows) == 1:
                    return int(rows[0]), 0
        # Tiled double accumulation avoids a full double-weight materialization.
        values = np.empty(len(rows), dtype="d")
        for j in range(0, len(rows), 1024):
            values[j : j + 1024] = self.w[rows[j : j + 1024]].astype("d") @ x
        possible = self._possible(rows, values, self.e * self.row_norm[rows] * mx)
        if len(possible) == 1:
            return int(possible[0]), 0
        return self._exact(x, possible), len(possible)

    def _input(self, x):
        x = np.asarray(x, dtype="f")
        if x.shape != (self.d,) or not np.isfinite(x).all():
            raise ValueError("invalid query")
        return x.astype("d")

    def full(self, x):
        x = self._input(x)
        rows = np.arange(self.n)
        return self._choose(x, rows)[0]

    def predict_full(self, x):
        """Skip the screening stage, not the precision certificate.

        Useful for unstructured inputs or small operators where screening costs
        more than the complete scan. Same decision guarantee and receipt.
        """
        x = self._input(x)
        winner, nexact = self._choose(x, np.arange(self.n))
        return winner, self._full_receipt(x, winner, nexact)

    def _full_receipt(self, x, winner, nexact):
        query = sha256(x.tobytes()).hexdigest()
        claim = Obligation(
            self.model_id,
            "argmax_index_mismatch",
            query,
            Evidence.EXACT,
            0.0,
            0.0,
            ASSUMPTIONS,
        )
        return DecisionReceipt(claim, self.n, self.n, nexact, winner)

    def predict_full_batch(self, queries):
        """Return the same decision and guarantee as predict_full for each row."""
        x = np.asarray(queries, dtype="f")
        if x.ndim != 2 or x.shape[1] != self.d or not np.isfinite(x).all():
            raise ValueError("invalid query panel")
        rows = np.arange(self.n)
        results = []
        # Bound the score and error working matrices independently of panel length.
        tile = max(1, min(32, 131072 // self.n))
        underflow = 4 * (self.d + 2) * np.finfo("f").tiny
        for start in range(0, len(x), tile):
            block = x[start : start + tile]
            mx = np.max(abs(block), axis=1).astype("d")
            safe = (
                (mx > 0)
                & (mx * self.row_norm.max() < np.finfo("f").max / 4)
                & (self.n >= 128)
            )
            scores = self.w @ block[safe].T if safe.any() else None
            slot = 0
            for j, query in enumerate(block):
                query64 = query.astype("d")
                if mx[j] == 0:
                    winner, nexact = 0, 0
                elif safe[j]:
                    values = scores[:, slot].astype("d")
                    slot += 1
                    if np.isfinite(values).all():
                        err = np.nextafter(
                            self.e32 * (self.row_norm * mx[j]) + underflow, np.inf
                        )
                        possible = self._possible(rows, values, err)
                        if len(possible) == 1:
                            winner, nexact = int(possible[0]), 0
                        else:
                            winner, nexact = self._choose(query64, possible)
                    else:
                        winner, nexact = self._choose(query64, rows)
                else:
                    winner, nexact = self._choose(query64, rows)
                results.append((winner, self._full_receipt(query64, winner, nexact)))
        return results

    def predict(self, x):
        x = self._input(x)
        # Residual subspace transport: coefficients may be imperfect. The
        # certificate pays for the actual reconstruction residual, not the
        # PCA fit quality or any distribution assumption.
        if not np.any(x):
            rows = np.array([0], dtype=int)
        elif self.basis is not None:
            d = x - self.anchor
            q = self.basis.T @ d
            reconstruction = self.basis @ q
            # q is treated as the exact stored floating-point vector. Bound
            # errors in d, Bq, W B, projected accumulation and final addition.
            size = np.max(abs(self.basis)) * np.sum(abs(q))
            scale = np.max(abs(x)) + np.max(abs(self.anchor)) + size
            residual = np.nextafter(
                np.max(abs(d - reconstruction)) + 8 * self.e * scale, np.inf
            )
            approximate = self.anchor_score + self.projected @ q
            error = self.row_norm * (residual + 8 * self.e * scale) * (1 + self.e)
            upper = np.nextafter(approximate + error, np.inf)
            i = int(np.argmax(approximate))
            v = float(self.w[i] @ x)
            lower = np.nextafter(
                v - self.e * self.row_norm[i] * np.max(abs(x)), -np.inf
            )
            active = upper >= lower
            active[i] = True
            rows = np.flatnonzero(active)
        else:
            # Anchor transport in the original coordinates, block granularity.
            r = np.nextafter(np.max(abs(x - self.anchor)) * (1 + self.e), np.inf)
            upper = np.nextafter(
                self.block_anchor + self.block_norm * r * (1 + self.e), np.inf
            )
            i = self.first
            v = float(self.w[i] @ x)
            lower = np.nextafter(
                v - self.e * self.row_norm[i] * np.max(abs(x)), -np.inf
            )
            active = upper >= lower
            active[i // self.block] = True
            rows = np.flatnonzero(np.repeat(active, self.block)[: self.n])
        if len(rows) > 0.4 * self.n:
            rows = np.arange(self.n)
        winner, nexact = self._choose(x, rows)
        query = sha256(x.tobytes()).hexdigest()
        claim = Obligation(
            self.model_id,
            "argmax_index_mismatch",
            query,
            Evidence.EXACT,
            0.0,
            0.0,
            ASSUMPTIONS,
        )
        return winner, DecisionReceipt(claim, len(rows), self.n, nexact, winner)

    def verify_receipt(self, x, winner, receipt):
        """Full-reference replay, independent of screening; not a cheap proof checker."""
        if not isinstance(receipt, DecisionReceipt) or type(winner) is not int:
            return False
        query = sha256(self._input(x).tobytes()).hexdigest()
        expected = Obligation(
            self.model_id,
            "argmax_index_mismatch",
            query,
            Evidence.EXACT,
            0.0,
            0.0,
            ASSUMPTIONS,
        )
        return (
            receipt.obligation == expected
            and receipt.winner == winner
            and receipt.total_rows == self.n
            and 0 <= receipt.rational_rows <= receipt.evaluated_rows <= self.n
            and self.full(x) == winner
        )
