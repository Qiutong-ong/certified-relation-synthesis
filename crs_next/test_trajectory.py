import unittest

import numpy as np

from . import EventGuard, Trajectory, repair, rollout
from .trajectory import flatten, windows


class Drift:
    def step(self, x):
        return x[:, :-1] + x[:, [-1]]


class Tests(unittest.TestCase):
    def test_reset_windows(self):
        for idx, _ in windows([3, 9, 7]):
            labels = np.repeat([0, 1, 2], [3, 9, 7])
            self.assertTrue((labels[idx] == labels[idx[:, 0], None]).all())

    def test_angle(self):
        _, d = flatten([(np.array([[3.1], [-3.1]]), np.zeros(1))], (0,))
        self.assertAlmostEqual(d[0, 0], 2 * np.pi - 6.2)
        with self.assertRaises(ValueError):
            flatten([(np.zeros((4, 1)), np.zeros(3))], (1,))

    def test_rollout(self):
        x = np.array([[1.0], [2.0]])
        y = rollout(Drift(), x, [[1, 2, 3], [2, 1, 0]])
        np.testing.assert_allclose(y[:, :, 0], [[2, 4, 7], [4, 5, 5]])
        self.assertEqual(x[0, 0], 1.0)
        with self.assertRaises(ValueError):
            rollout(Drift(), x, [[np.nan], [0]])

    def test_guard(self):
        episodes = [
            (np.array([[1.0, 3.0], [0.0, 0.0], [1.0, i]]), [1.0, 2.0])
            for i in range(1, 6)
        ]
        model = EventGuard(Drift(), episodes)
        actual = model.step(np.array([[0.2, 1.0, -0.4], [0.1, 2.0, 0.1]]))
        np.testing.assert_allclose(actual, [[0.0, 0.0], [0.2, 2.1]])

    def test_training(self):
        rng = np.random.default_rng(19)
        data = []
        for _ in range(28):
            u = rng.normal(size=24)
            y = np.r_[0.0, np.cumsum(0.2 * u)]
            data.append(((y + rng.normal(size=25) * 0.002)[:, None], u))
        m = Trajectory(data)
        pred = m.rollout([[0.0]], [[1.0, 1.0, 1.0]])
        self.assertLess(abs(pred[0, -1, 0] - 0.6), 0.02)
        with self.assertRaises(ValueError):
            m.condition([[[1.0], [0.2]]], [[1.0]], [0.0])
        s = m.condition([[[0.0], [0.2], [0.4]]], [[1.0, 1.0]], [1.0])
        self.assertLess(abs(s[0, 0] - 0.4), 0.02)

    def test_corruption(self):
        x = np.arange(80.0)[:, None]
        y = x[:, 0].copy()
        y[40] = 1.0e4
        fixed, w = repair(x, y)
        self.assertLess(abs(fixed[40] - 40), 5)
        self.assertEqual(w[40], 1.0)
        self.assertEqual(y[40], 1.0e4)
