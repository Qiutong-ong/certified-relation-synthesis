import unittest

import numpy as np

from . import Continuous, LadderGate, Model


class Release(unittest.TestCase):
    def test_continuous(self):
        x = np.random.default_rng(101).normal(size=(47, 3))
        m = Model(
            [("*", 0, 1), ("*", 1, 1), ("-", 2, -1.0), ("*", 1, 2), ("cos", 0), 1.0],
            np.arange(1.0, 7.0),
            -0.2,
            0.0,
        )
        for column in (False, True):
            plan = Continuous(m, 3, column=column)
            np.testing.assert_allclose(
                plan.predict(x[::-1]), m.predict(x[::-1]), atol=1.0e-12
            )
            self.assertEqual(plan.predict(x[:0]).size, 0)
            with self.assertRaises(ValueError):
                plan.predict(x[:, :2])
            with self.assertRaises(ValueError):
                plan.predict([[1, 2, np.nan]])

    def test_ast_rejection(self):
        for node in [9, ("invalid", 0), float("inf")]:
            with self.assertRaises(ValueError):
                Continuous(Model([node], np.ones(1), 0.0, 0.0), 2)

    def test_audit_stops(self):
        p = np.linspace(0.001, 0.49, 2000)
        g = np.zeros(len(p), int)
        y = np.zeros(len(p))
        y[850:1200] = 1
        gate = LadderGate(p, g, "a")
        self.assertFalse(gate.apply(p, g, "a")[0].any())
        idx, ok = gate.audit(p, g, y)
        self.assertTrue(ok)
        self.assertEqual(len(gate.trace[0]), idx[0] + 2)
        self.assertLess(gate.trace[0][-2][-1], 0.15)
        self.assertGreater(gate.trace[0][-1][-1], 0.15)
        self.assertFalse(gate.apply(p, g, "b")[0].any())
        with self.assertRaises(RuntimeError):
            gate.audit(p, g, y)

    def test_group_failure(self):
        p = np.linspace(0.001, 0.3, 1000)
        g = np.arange(len(p)) % 2
        gate = LadderGate(p, g, "a")
        with self.assertRaises(ValueError):
            gate.audit(p, g * 0, g)
        self.assertFalse(gate.apply(p, g, "a")[0].any())
        gate = LadderGate(p, g, "a")
        self.assertFalse(gate.audit(p, g, g)[1])
        self.assertFalse(gate.apply(p, g, "a")[0].any())
