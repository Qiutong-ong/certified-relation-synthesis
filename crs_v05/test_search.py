import unittest, tempfile, json
from pathlib import Path
import numpy as np
from .synth import solve
from .bank import Bank


class TestSearch(unittest.TestCase):
    def setUp(self):
        self.X = np.random.default_rng(402).uniform(0.2, 1.7, (230, 3))

    def test_hidden(self):
        x, y, z = self.X.T
        t = 3 * np.sin(x * y) + 2 * np.cos(z) - 1
        m = solve(self.X[:120], t[:120], self.X[120:170], t[120:170])
        np.testing.assert_allclose(m.predict(self.X[170:]), t[170:], atol=1e-9)

    def test_inner_gain(self):
        X = np.random.default_rng(7).uniform(0.3, 1.6, (256, 5))
        a, b, c, d, e = X.T
        y = np.sin(1.321 * a - b) * (c + 0.434 * d)
        m = solve(X[:128], y[:128], X[128:192], y[128:192])
        np.testing.assert_allclose(m.predict(X[192:]), y[192:], atol=1e-6)

    def test_complement(self):
        X = np.random.default_rng(14).uniform(0.4, 1.8, (230, 5))
        a, b, c, d, e = X.T
        y = np.sqrt((a + b) * c) / (d + e)
        m = solve(X[:128], y[:128], X[128:192], y[128:192])
        np.testing.assert_allclose(m.predict(X[192:]), y[192:], atol=1e-9)

    def test_constant(self):
        self.assertEqual(
            solve(self.X[:20], np.ones(20), self.X[20:30], np.ones(10)).bias, 1.0
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            solve(self.X[:30], np.ones(30), self.X[:20], np.full(20, np.nan))

    def test_reject(self):
        b = Bank()
        x, y, z = self.X.T
        t = x * y
        t[170:] += z[170:]
        self.assertEqual(
            b.learn("s", list("xyz"), self.X, t, 120, 50)["status"], "rejected"
        )
        self.assertFalse(b.rules)

    def test_bank(self):
        x, y, z = self.X.T
        b = Bank()
        b.learn("m", list("xyz"), self.X, x / y, 120, 50)
        b.learn("n", ["m", "z"], np.column_stack([x / y, z]), x / y + z, 120, 50)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "a.json"
            b.save(path)
            saved = Bank.load(path)
            np.testing.assert_allclose(
                saved.predict("n", {"x": x, "y": y, "z": z}), x / y + z, atol=1e-10
            )
            self.assertEqual(saved.invalidate("x"), ["m", "n", "x"])
            with self.assertRaises(ArithmeticError):
                b.predict("m", dict(x=x, y=y * 0))
            records = json.loads(path.read_text())
            records["m"]["nodes"] = [["unsupported", 0, 1]]
            path.write_text(json.dumps(records))
            with self.assertRaises(ValueError):
                Bank.load(path)


if __name__ == "__main__":
    unittest.main()
