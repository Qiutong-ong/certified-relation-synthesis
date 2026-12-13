from .synth import value, Search
from .growth import monomial
from . import balance
import unittest, numpy as np


class TestBalance(unittest.TestCase):
    def test_unknown_scale(self):
        from . import scale

        X = np.random.default_rng(913).uniform(0.3, 2.0, (256, 4))
        a, b, c, d = X.T
        y = 2.57 * a * b / (1 + 1.34 * d**2 / c)
        s = Search(X[:128], y[:128], X[128:192], y[128:192])
        scale.search(s)
        np.testing.assert_allclose(s.best[1].predict(X[192:]), y[192:], rtol=1e-9)

    def test_index_one(self):
        a = np.random.default_rng(6).normal(size=(40, 4))
        np.testing.assert_allclose(value(monomial([0, 1, 1, 0]), a), a[:, 1] * a[:, 2])

    def check(self, X, y):
        s = Search(X[:128], y[:128], X[128:192], y[128:192])
        with np.errstate(all="ignore"):
            balance.search(s)
        np.testing.assert_allclose(
            s.best[1].predict(X[192:]), y[192:], rtol=1e-8, atol=1e-10
        )

    def test_cancel(self):
        X = np.random.default_rng(8).uniform(1, 4, (300, 5))
        a, b, c, d, e = X.T
        self.check(X, 3.5 * (a + b) * c**1.3 / (d + e))

    def test_fractional_pair(self):
        X = np.random.default_rng(931).uniform(1, 3, (270, 5))
        a, b, c, d, e = X.T
        self.check(X, 1.9 * (a + b) ** 0.71 * c**1.34 / (d + e) ** 1.29)

    def test_signed(self):
        X = np.random.default_rng(2).uniform(-2, 2, (300, 4))
        a, b, c, d = X.T
        self.check(X, b * c * (a - d))

    def test_energysum(self):
        X = np.random.default_rng(1).uniform(0.2, 4, (300, 6))
        a, b, c, d, e, f = X.T
        self.check(X, 2 * ((a - b) ** 2 + (c - d) ** 2 + (e - f) ** 2) ** 0.5)
