import unittest
from unittest.mock import patch
from fractions import Fraction
import numpy as np
from crs_v05.synth import Search, solve
from . import CertifiedArgmax, AdaptiveArgmax


class FusionTests(unittest.TestCase):
    def test_counterexample_splits_short_fingerprint(self):
        a = np.arange(24.0, dtype=float)
        b = a.copy()
        b[12:20] = b[12:20][::-1]
        X = np.column_stack((a, b))
        y = b.copy()
        old = Search(X[:20], y[:20], X[20:], y[20:])
        new = Search(X[:20], y[:20], X[20:], y[20:], refinement=True)
        for s in (old, new):
            s.add(0)
            s.add(1)
            s.add(1)
        self.assertEqual(old.nodes, [0])
        self.assertEqual(new.nodes, [0, 1])
        self.assertEqual(new.index.merged, 1)
        witness = new.index.witnesses[0]
        self.assertGreaterEqual(witness.witness, 12)
        self.assertGreater(witness.gap, 0)
        old.select([0])
        new.select([1])
        self.assertLess(new.best[1].validation, 1e-12)
        self.assertGreater(old.best[1].validation, 0.01)

    def test_empirical_affine_dedup(self):
        a = np.linspace(1, 2, 20)
        X = np.column_stack((a, 2 * a + 3, -a))
        s = Search(X[:16], a[:16], X[16:], a[16:], refinement=True)
        for i in range(3):
            s.add(i)
        self.assertEqual(s.nodes, [0])
        self.assertEqual(s.index.merged, 2)

    def test_opt_in_solver(self):
        r = np.random.default_rng(4)
        X = r.uniform(0.3, 2, (90, 3))
        y = X[:, 0] * X[:, 1] + X[:, 2]
        m = solve(X[:50], y[:50], X[50:70], y[50:70], refinement=True)
        np.testing.assert_allclose(m.predict(X[70:]), y[70:], atol=1e-8)

    def test_extension_shares_frozen_storage_and_receipts(self):
        r = np.random.default_rng(44)
        w = r.normal(size=(31, 12)).astype("f")
        x = r.normal(size=12).astype("f")
        a = CertifiedArgmax(w, x, basis=np.eye(12, 2))
        b = a.extend_basis(np.eye(12)[:, 2:4])
        c = b.extend_basis(np.eye(12)[:, 4:5])
        self.assertIs(a.w, b.w)
        self.assertIs(b.w, c.w)
        self.assertIs(a.anchor, c.anchor)
        self.assertNotEqual(a.model_id, b.model_id)
        self.assertEqual(a.basis.shape[1], 2)
        np.testing.assert_array_equal(a.projected, b.projected[:, :2])
        np.testing.assert_array_equal(b.projected, c.projected[:, :4])
        for q in [x, -x, np.zeros_like(x), r.normal(size=12).astype("f")]:
            ref = max(
                range(len(w)),
                key=lambda i: (
                    sum(
                        Fraction(float(j)) * Fraction(float(k)) for j, k in zip(w[i], q)
                    ),
                    -i,
                ),
            )
            for m in (a, b, c):
                i, receipt = m.predict(q)
                self.assertEqual(i, ref)
                self.assertTrue(m.verify_receipt(q, i, receipt))
        i, receipt = a.predict(x)
        self.assertFalse(b.verify_receipt(x, i, receipt))
        with self.assertRaises(AttributeError):
            b.basis = None
        with self.assertRaises(ValueError):
            a.extend_basis(np.ones((12, 11)))

    def test_full_receipt_same_guarantee(self):
        w = np.array([[1e20, 2, -1e20], [1e20, 3, -1e20]], dtype="f")
        x = np.ones(3, "f")
        m = CertifiedArgmax(w, x)
        i, r = m.predict_full(x)
        self.assertEqual(i, 1)
        self.assertEqual(r.evaluated_rows, 2)
        self.assertTrue(m.verify_receipt(x, i, r))

    def test_extension_from_anchor(self):
        w = np.eye(5, dtype="f")
        x = np.arange(5, dtype="f")
        a = CertifiedArgmax(w, x)
        b = a.extend_basis(np.eye(5, 3))
        self.assertIsNone(a.basis)
        self.assertEqual(b.predict(-x)[0], 0)
        self.assertEqual(b.predict(x)[0], 4)

    def test_adaptive_budget_and_overlap(self):
        r = np.random.default_rng(5)
        w = r.normal(size=(50, 8)).astype("f")
        v = r.normal(size=(12, 8)).astype("f")
        a = CertifiedArgmax(w, v[0])
        b = AdaptiveArgmax(a, hard_fraction=0.0001, max_examples=3)
        for x in v[1:5]:
            b.predict(x)
        self.assertEqual(b.pending, 3)
        self.assertFalse(b.adapt(v[5:9], horizon=0).accepted)
        with self.assertRaises(ValueError):
            b.adapt(v[1:5], horizon=100)
        # Impossible minimum gain, so no replacement (deterministic cost gate).
        report = b.adapt(v[5:9], horizon=1, min_gain=0.999999)
        self.assertFalse(report.accepted)
        self.assertIs(b.model, a)
        self.assertEqual(b.pending, 0)
        i, receipt = b.predict(v[9])
        self.assertTrue(b.verify_receipt(v[9], i, receipt))

    def test_adaptive_acceptance_and_old_receipt(self):
        r = np.random.default_rng(4)
        w = r.normal(size=(40, 8)).astype("f")
        v = r.normal(size=(12, 8)).astype("f")
        a = CertifiedArgmax(w, v[0])
        b = AdaptiveArgmax(a, hard_fraction=0.0001)
        i, receipt = b.predict(v[1])
        b.predict(v[2])
        b.predict(v[3])
        # Controlled timing tests the policy, not a speed claim.
        with patch(
            "crs_next.adaptive_argmax._timings", return_value=(0.01, 0.001, 0.005)
        ):
            rep = b.adapt(v[4:8], horizon=10000)
        self.assertTrue(rep.accepted)
        self.assertEqual(b.rank, 2)
        self.assertTrue(b.verify_receipt(v[1], i, receipt))
        self.assertNotEqual(a.model_id, b.model.model_id)
        j, t = b.predict(v[8])
        self.assertEqual(j, a.full(v[8]))
        self.assertTrue(b.verify_receipt(v[8], j, t))

    def test_direct_full_can_win_adaptation(self):
        r = np.random.default_rng(3)
        w = r.normal(size=(50, 8)).astype("f")
        v = r.normal(size=(12, 8)).astype("f")
        a = CertifiedArgmax(w, v[0])
        b = AdaptiveArgmax(a, hard_fraction=0.0001)
        for x in v[1:4]:
            b.predict(x)
        with patch(
            "crs_next.adaptive_argmax._timings", return_value=(0.01, 0.005, 0.001)
        ):
            rep = b.adapt(v[4:8], horizon=10000)
        self.assertTrue(rep.accepted)
        self.assertEqual(b.execution, "full")
        self.assertIs(b.model, a)
        i, t = b.predict(v[8])
        self.assertEqual(t.evaluated_rows, len(w))
        self.assertTrue(b.verify_receipt(v[8], i, t))

    def test_batch_matches_independent_fraction_and_receipt(self):
        rng = np.random.default_rng(938)
        weights = rng.integers(-8, 8, size=(257, 6)).astype("f")
        weights[0] = weights[1] = [1e20, 6, -1e20, 0, 0, 0]
        weights[2] = [1e20, 7, -1e20, 0, 0, 0]
        model = CertifiedArgmax(weights, np.zeros(6), quotient=False)
        cases = np.vstack(
            (
                rng.normal(size=(33, 6)),
                np.zeros(6),
                [1, 1, 1, 0, 0, 0],
                np.full(6, np.finfo("f").max),
                np.full(6, np.finfo("f").smallest_subnormal),
            )
        ).astype("f")
        for query, (winner, receipt) in zip(
            cases, model.predict_full_batch(cases), strict=True
        ):
            expected = max(
                range(len(weights)),
                key=lambda i: (
                    sum(
                        Fraction(float(w)) * Fraction(float(x))
                        for w, x in zip(weights[i], query)
                    ),
                    -i,
                ),
            )
            self.assertEqual(winner, expected)
            self.assertTrue(model.verify_receipt(query, winner, receipt))
        self.assertEqual(model.predict_full_batch(np.empty((0, 6))), [])

    def test_gate_rejects_gain_that_does_not_transfer(self):
        rng = np.random.default_rng(23)
        w = rng.normal(size=(50, 8)).astype("f")
        q = rng.normal(size=(20, 8)).astype("f")
        model = CertifiedArgmax(w, q[0])
        learner = AdaptiveArgmax(model, hard_fraction=0.0001)
        for query in q[1:5]:
            learner.predict(query)
        with patch(
            "crs_next.adaptive_argmax._timings",
            side_effect=[(0.01, 0.001, 0.005), (0.01, 0.02, 0.006)],
        ):
            result = learner.adapt(q[5:], horizon=10000)
        self.assertFalse(result.accepted)
        self.assertIs(learner.model, model)
