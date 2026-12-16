import unittest

import numpy as np

from . import CoverageTracker, PanelForecast, Wide


class WideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x = np.random.default_rng(2).normal(size=(1500, 4)).astype("f")
        cls.x = x
        cls.api = PanelForecast(12, weekly=True).fit(x[:700], x[700:1000])
        cls.t = np.arange(1000, 1300, 24)
        cls.z = x[cls.t[:, None] + np.arange(-336, 0)]

    def test_rollout(self):
        model = self.api.core.core
        z = self.z[:2]
        y = model.rollout(z, 48, block=24)
        a = model.rollout(z, 24)
        b = model.rollout(np.concatenate((z[:, 24:], a), axis=1), 24)
        np.testing.assert_allclose(y, np.concatenate((a, b), 1), atol=1e-5)
        self.assertTrue(np.all(model.links != np.arange(4)[:, None]))

    def test_weekly(self):
        y = self.api.forecast(self.z, origins=self.t)
        self.assertEqual(y.shape, (len(self.t), 96, 4))
        np.testing.assert_allclose(
            y[:, :24],
            self.api.forecast(self.z, 24, block=24, origins=self.t),
            atol=1e-5,
        )
        for bad in [None, self.t[:-1], self.t.astype(float)]:
            with self.assertRaises(ValueError):
                self.api.forecast(self.z, origins=bad)
        with self.assertRaises(ValueError):
            self.api.forecast(self.z[:, :, :1], origins=self.t)

    def test_calibration(self):
        targets = self.x[self.t[:, None] + np.arange(12)]
        mask = np.ones_like(targets, bool)
        mask[:, :, 0] = False
        self.api.calibrate(self.z, targets, mask, origins=self.t)
        lo, point, hi = self.api.interval(self.x[964:1300][None], origins=[1300])
        self.assertTrue(np.isinf(hi[:, :, 0]).all() and np.isfinite(lo[:, :, 1:]).all())
        self.assertTrue((lo <= point).all() and (point <= hi).all())

    def test_no_neighbors(self):
        y = self.x[:, :1]
        model = Wide().fit(y[:700], y[700:1000])
        self.assertEqual(model.links.shape, (1, 0))
        z = y[664:1000][None]
        np.testing.assert_array_equal(model.rollout(z), model.rollout(z, coupled=False))

    def test_feedback(self):
        y = np.zeros((3, 2))
        tracker = CoverageTracker(y + 1, np.ones(2))
        tracker.update(100, y, y + 9, np.array([[True, False]] * 3))
        hi = tracker.bounds(y)[1]
        self.assertTrue((hi[:, 0] > 1).all() and (hi[:, 1] == 1).all())
        with self.assertRaises(ValueError):
            tracker.update(102, y, y)
        tracker.update(103, y, y)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            Wide(period=336)
        with self.assertRaises(ValueError):
            self.api.forecast(self.z * np.nan, origins=self.t)
        with self.assertRaises(ValueError):
            PanelForecast().fit(self.x[:700], self.x[700:1000, :1])
