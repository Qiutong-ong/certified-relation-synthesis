import unittest

import numpy as np

from . import FrontierPlanner, Horizon, Replay, frontier, transport
from .test_horizon import linear


class FrontierTest(unittest.TestCase):
    def test_objective(self):
        rng = np.random.default_rng(227)
        p = np.sort(rng.uniform(size=(40, 32)), axis=1)
        price = frontier(p)
        self.assertTrue((np.diff(price, axis=1) >= -1e-12).all())
        for penalty in [1.0, 10.0, 20.0, 48.0, 100.0, 1000.0]:
            objective = np.cumsum(1 - p, axis=1) - penalty * p
            exact = np.argmax(np.column_stack((np.zeros(len(p)), objective)), axis=1)
            np.testing.assert_array_equal((price < 1 / penalty).sum(1), exact)

    def test_pool(self):
        np.testing.assert_allclose(
            frontier([[0.3, 0.3, 0.3]]), np.full((1, 3), 0.3 / 2.1)
        )
        for p in [[[0.3, 0.2]], [[-0.1]], [[np.nan]], [[1.3]], []]:
            with self.assertRaises(ValueError):
                frontier(p)

    def setUp(self):
        rng = np.random.default_rng(77)
        self.m = linear()
        self.e = Horizon(self.m, rng.normal(size=(180, 2)))
        self.obs = rng.normal(size=(40, 9, 2)) * 0.05
        self.a = rng.normal(size=(40, 8))
        self.u = rng.normal(size=(40, 24))

    def test_compiled(self):
        ref = Replay.from_model(self.e, self.m)
        p = FrontierPlanner(ref)
        n = FrontierPlanner(ref, native=True)
        inputs = (self.obs, self.a, self.u)
        a, s = p.score(*inputs, 0.15)
        b, t = n.score(*inputs, 0.15)
        np.testing.assert_allclose(a, b, atol=1.0e-11)
        np.testing.assert_allclose(s, t, atol=1.0e-10)
        with self.assertRaises(RuntimeError):
            p.predict(*inputs)
        gate = p.calibrate(*inputs, a + 0.2)
        with self.assertRaises(RuntimeError):
            p.calibrate(*inputs, a)
        y, k = p.predict(*inputs)
        np.testing.assert_array_equal(gate.lengths(s), k)
        self.assertTrue(np.isnan(y[np.arange(24) >= k[:, None]]).all())
        with self.assertRaises(ValueError):
            p.predict(self.obs, self.a, self.u[:, :10])

    def test_transport(self):
        episodes = []
        for act in self.u[:12]:
            v = np.r_[0.0, np.cumsum(0.07 * act)]
            x = np.r_[0.0, np.cumsum(0.2 * v[1:])]
            episodes.append((np.column_stack([x, v]), act))
        adapted, (old, new) = transport(self.m, episodes)
        self.assertLess(new, old)
        self.assertAlmostEqual(adapted.models[1].weights[0], 0.07)
        self.assertAlmostEqual(self.m.models[1].weights[0], 0.1)
        with self.assertRaises(ValueError):
            transport(self.m, episodes[:2])
