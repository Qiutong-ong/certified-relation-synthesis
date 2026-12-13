import unittest
import numpy as np
from . import solve, Bank, __version__


class TestStable(unittest.TestCase):
    def test_signed_shift(self):
        rng = np.random.default_rng(103)
        x = rng.normal(size=(800, 18))
        y = np.abs(x[:, 0]) + x[:, 3] * x[:, 4] - x[:, 7]
        y[:600] += rng.normal(0, 0.05, 600)
        m = solve(x[:450], y[:450], x[450:600], y[450:600])
        p = m.predict(x[600:])
        self.assertLess(np.mean((p - y[600:]) ** 2), 0.03)
        self.assertEqual(__version__, "0.5")

    def test_zero_and_flat_axes(self):
        x = np.zeros((160, 3))
        x[:, 1] = np.linspace(-1, 1, 160)
        m = solve(x[:110], x[:110, 1], x[110:135], x[110:135, 1], mode="stable")
        np.testing.assert_allclose(m.predict(x[135:]), x[135:, 1])
        with self.assertRaises(ValueError):
            solve(x[:100], x[:100, 1], x[100:], x[100:, 1], mode="unknown")

    def test_abs_roundtrip(self):
        import tempfile
        from pathlib import Path

        b = Bank()
        b.rules["f"] = dict(
            nodes=[("abs", 0)],
            weights=[1.0],
            bias=0.0,
            columns=["x"],
            dependencies=["x"],
        )
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "rules.json"
            b.save(file)
            np.testing.assert_equal(
                Bank.load(file).predict("f", {"x": np.array([-2.0, 1.0])}), [2.0, 1.0]
            )
