"""Smoke tests for the public API and scorecard."""

import unittest
from pathlib import Path
import numpy as np
from . import solve, Bank
from .report import build


class Regression(unittest.TestCase):
    def test_regime(self):
        rng = np.random.default_rng(602)
        X = rng.uniform(-2.0, 2.0, (540, 4))
        x, y, z, _ = X.T
        t = y * np.abs(x) + z
        model = solve(X[:300], t[:300], X[300:420], t[300:420], mode="stable")
        self.assertLess(np.mean((model.predict(X[420:]) - t[420:]) ** 2), 0.1)

    def test_small_inputs(self):
        x = np.arange(16.0)[:, None]
        m = solve(x[:10], x[:10, 0], x[10:], x[10:, 0], mode="stable")
        np.testing.assert_allclose(m.predict(x), x[:, 0], atol=1.0e-12)

    def test_holdout_rejection(self):
        x = np.linspace(-2.0, 2.0, 140)[:, None]
        y = x[:, 0].copy()
        y[110:] *= -1
        b = Bank()
        result = b.learn("f", ["x"], x, y, 80, 30, mode="stable")
        self.assertEqual(result["status"], "rejected")
        self.assertFalse(b.rules)

    def test_scorecard(self):
        root = Path(__file__).parent
        self.assertEqual(build(root / "records"), (root / "RESULTS.md").read_text())
