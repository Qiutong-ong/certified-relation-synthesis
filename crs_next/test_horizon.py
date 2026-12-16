import unittest

import numpy as np

from . import Horizon, Model, Planner, PrefixGate, Trajectory


def linear():
    m = object.__new__(Trajectory)
    m.width = 3
    m.base = None
    m.angles = ()
    m.models = [
        Model([1], np.array([0.2]), 0.0, 0.0),
        Model([2], np.array([0.1]), 0.0, 0.0),
    ]
    m.lo = np.array([-np.inf, -1.0])
    m.hi = -m.lo
    m.links = {0: (1, 0.2, True)}
    return m


class HorizonTest(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(330)
        self.m = linear()
        self.e = Horizon(self.m, r.normal(size=(120, 2)))
        self.p = Planner(self.e)
        self.u = r.normal(size=(13, 15))
        s = r.normal(size=(13, 6, 2)) * 0.1
        self.o = self.e.estimate(s, self.u[:, :5])

    def test_exact(self):
        s = np.zeros((13, 6, 2))
        s[:, 1:] = self.m.rollout(s[:, 0], self.u[:, :5])
        est = self.e.estimate(s, self.u[:, :5])
        np.testing.assert_allclose(est.state, s[:, -1], atol=1e-8)

    def test_prefix(self):
        s = np.tile([1.0, 3.0, 2.0, 5.0], (19, 1))
        err = s * 0.1
        g = PrefixGate.fit(s, err, tolerance=0.2)
        self.assertEqual(g.threshold, 3.0)
        np.testing.assert_array_equal(g.lengths(s), np.ones(19))
        self.assertEqual(PrefixGate.fit(s[:3], err[:3]).lengths(s).sum(), 0)
        self.assertEqual(PrefixGate.fit(s, err, tolerance=1.0).lengths(s).sum(), s.size)

    def test_budget(self):
        ref = self.m.rollout(self.o.state, self.u)
        for budget in (13, 14, 29, 81, 180, 194, 195):
            for method in ("risk", "equal", "spread"):
                y, _, k, work = self.p.predict(
                    self.o, self.u, budget=budget, mode=method
                )
                self.assertEqual(work, budget)
                self.assertEqual(k.sum(), budget)
                mask = np.arange(15) < k[:, None]
                self.assertTrue(np.isnan(y[~mask]).all())
                np.testing.assert_allclose(y[mask], ref[mask])

    def test_native(self):
        native = Planner(self.e, native=True)
        ref, r, _, _ = self.p.predict(self.o, self.u)
        for cutoff in (-np.inf, float(np.median(r)), np.inf):
            g = PrefixGate(cutoff, 15, 0.15, 0.1)
            y, _, k, units = native.predict(self.o, self.u, gate=g)
            np.testing.assert_array_equal(k, g.lengths(r))
            self.assertEqual(units, int(k.sum() + (k < 15).sum()))
            ok = np.arange(15) < k[:, None]
            np.testing.assert_allclose(y[ok], ref[ok])
            self.assertTrue(np.isnan(y[~ok]).all())

    def test_combined(self):
        y, _, _, _ = self.p.predict(self.o, self.u)
        gate = self.p.calibrate(self.o, self.u, y + 0.5, tolerance=0.1)
        _, _, k, used = self.p.predict(self.o, self.u, gate=gate, budget=88, block=1)
        self.assertLessEqual(used, 88)
        self.assertLessEqual(k.sum(), used)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.p.predict(self.o, self.u, budget=1)
        with self.assertRaises(ValueError):
            self.p.predict(self.o, self.u, gate=PrefixGate(1.0, 7, 0.1, 0.1))
        with self.assertRaises(ValueError):
            self.e.estimate(np.zeros((5, 2, 2)), np.zeros((5, 1)))
        with self.assertRaises(ValueError):
            PrefixGate.fit([[1]], [[np.nan]])
