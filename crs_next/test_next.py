import unittest

import numpy as np

from crs_v05 import Model

from .grid import Grid
from .risk import FrozenGate, Router, certify
from .world import World


class TestNext(unittest.TestCase):
    def setUp(self):
        self.p = np.linspace(0.01, 0.4, 900)
        self.g = np.arange(900) % 3
        self.y = np.zeros(900)
        self.r = Router(self.p, self.g, self.y)

    def test_quota(self):
        for mode in ["balanced", "raw", "prefix", "quota", "pooled"]:
            m = self.r.route(self.p, self.g, mode=mode)
            self.assertEqual(m.sum(), 720)
            for k in range(3):
                self.assertGreaterEqual(m[self.g == k].sum(), 180)

    def test_invalid(self):
        for p, g in [
            ([0.1], [99]),
            ([np.nan], [0]),
            ([1.2], [0]),
            ([0.5, 0.5, 0.5], [0, 1, 2]),
        ]:
            with self.assertRaises(ValueError):
                self.r.route(p, g, coverage=0.6, floor=0.6)

    def test_missing(self):
        u, passed = certify(
            self.p, self.g, self.y, {0: 0.5, 1: 0.5, 2: 0.5, 3: 0.5}, 0.15
        )
        self.assertFalse(passed)
        self.assertEqual(u[3], 1.0)

    def test_gate(self):
        gate = FrozenGate(self.r, self.p, self.g, "m")
        self.assertFalse(gate.apply(self.p, self.g, "m")[0].any())
        self.assertTrue(gate.audit(self.p, self.g, self.y)[1])
        with self.assertRaises(RuntimeError):
            gate.audit(self.p, self.g, self.y)
        self.assertEqual(gate.apply(self.p, self.g, "m")[0].sum(), 720)
        self.assertFalse(gate.apply(self.p, self.g, "other")[0].any())
        self.assertFalse(gate.apply(1 - self.p, self.g, "m")[0].any())
        self.assertFalse(gate.apply(self.p, self.g + 1, "m")[0].any())

    def test_grid(self):
        m = Model(
            [0, ("*", 0, 1), ("sin", 1), 1.0], np.array([1.0, 2.0, 3.0, 4.0]), -0.5, 0.0
        )
        axes = [np.arange(4.0), np.arange(7.0)]
        c = np.indices((4, 7)).reshape(2, -1).T
        for merge in [True, False]:
            plan = Grid(m, axes, merge=merge)
            np.testing.assert_allclose(plan.predict(c), m.predict(c))
            for invalid in [[[-1, 0]], [[1, 7]], [[1.0, 1.0]]]:
                with self.assertRaises(ValueError):
                    plan.predict(invalid)
        with self.assertRaises(ValueError):
            Grid(m, axes, limit=8)

    def test_world(self):
        x = np.random.default_rng(5).normal(size=(500, 2))
        delta = (x[:, 1] / (1 + 0.4 * np.cos(x[:, 0]) ** 2))[:, None]
        model = World(x[:400], delta[:400])
        np.testing.assert_allclose(
            model.step(x[400:]), x[400:, :1] + delta[400:], atol=1.0e-8
        )
