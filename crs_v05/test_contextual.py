import unittest

import numpy as np

from .synth import Search, solve


class ContextualTests(unittest.TestCase):
    def test_affine_merge_does_not_imply_nonlinear_merge(self):
        a = np.linspace(0.2, 1.9, 60)
        x = np.column_stack((a, a + 1))
        y = np.sin(x.sum(1))
        with np.errstate(all="ignore"):
            basic = Search(x[:30], y[:30], x[30:45], y[30:45], refinement=True)
            revised = Search(
                x[:30], y[:30], x[30:45], y[30:45], refinement=True, guarded=True
            )
            basic.seeds()
            revised.seeds()
        node = ("sin", ("+", 0, 1))
        self.assertNotIn(node, basic.nodes)
        self.assertIn(node, revised.nodes)
        model = solve(x[:30], y[:30], x[30:45], y[30:45], mode="symbolic_guarded")
        np.testing.assert_allclose(model.predict(x[45:]), y[45:], atol=1e-8)

    def test_guard_prefers_shorter_under_one_se(self):
        x = np.linspace(-1, 1, 20)[:, None]
        y = x[:, 0]
        s = Search(x[:10], y[:10], x[10:], y[10:], guarded=True)
        simple = s.shortlist[0][0]
        better = type(simple)([0], np.array([1.0]), 0.0, 0.5)
        s.shortlist = {
            0: (simple, np.array([0.0] * 9 + [2.0])),
            3: (better, np.array([0.01] * 10)),
        }
        s.best = ((0.5, 3, 0.5), better)
        self.assertIs(s.guarded_pick(), simple)

    def test_cross_fold_corrections_leave_an_exact_law_unchanged(self):
        from .precondition import solve_residual

        x = np.random.default_rng(93).uniform(0.3, 2.0, (84, 3))
        y = x[:, 0] * x[:, 1] + x[:, 2]
        model = solve_residual(x[:48], y[:48], x[48:66], y[48:66])
        np.testing.assert_allclose(model.predict(x[66:]), y[66:], atol=1e-8)
