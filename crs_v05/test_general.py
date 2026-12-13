import unittest
import numpy as np
from . import solve, calibrate
from .calibration import offset
from .regions import fit_regions, repeated
from .synth import Search


class General(unittest.TestCase):
    def test_offset(self):
        x = np.arange(150.0)[:, None]
        m = solve(x[:60], x[:60, 0], x[60:90], x[60:90, 0])
        c = calibrate(m, x[90:], x[90:, 0] - 3)
        self.assertAlmostEqual(m.bias, 0.0)
        self.assertAlmostEqual(c.bias, -3.0)
        self.assertEqual(offset(np.repeat([5.0, -5.0], 60), np.zeros(120)), 0)
        with self.assertRaises(ValueError):
            offset([1], [1])

    def test_switch(self):
        rng = np.random.default_rng(809)
        x = rng.uniform(-1.0, 1.0, (600, 3))
        y = np.tanh(15 * x[:, 0]) * np.tanh(15 * x[:, 1])
        s = Search(x[:340], y[:340], x[340:460], y[340:460])
        fit_regions(s)
        self.assertLess(np.mean((s.best[1].predict(x[460:]) - y[460:]) ** 2), 0.12)

    def test_repeats(self):
        x = np.tile(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float), (60, 1))
        y = x[:, 0] * x[:, 1]
        s = Search(x[:160], y[:160], x[160:200], y[160:200])
        repeated(s)
        np.testing.assert_allclose(s.best[1].predict(x[200:]), y[200:], atol=1.0e-8)
