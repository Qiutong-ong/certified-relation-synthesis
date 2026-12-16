import unittest
from fractions import Fraction

import numpy as np

from .certified_argmax import CertifiedArgmax
from .coordinate_argmax import CoordinateArgmax, coordinate_order


class CoordinateTests(unittest.TestCase):
    def test_elimination_and_ties_against_fraction(self):
        rng = np.random.default_rng(771)
        weights = rng.normal(size=(200, 8)).astype("f")
        weights[:3] = [1, 0, 0, 0, 0, 0, 0, 0]
        weights[:, 1] = -3
        base = CertifiedArgmax(weights, np.zeros(8), quotient=False)
        order = coordinate_order(base, rng.normal(size=(11, 8)))
        model = CoordinateArgmax(base, order, 4, groups=3)
        cases = [
            *rng.normal(size=(16, 8)).astype("f"),
            np.zeros(8, "f"),
            np.full(8, np.finfo("f").max),
            np.full(8, np.finfo("f").smallest_subnormal),
        ]
        for query in cases:
            exact = [
                sum(
                    Fraction(float(a)) * Fraction(float(b))
                    for a, b in zip(row, query, strict=True)
                )
                for row in weights
            ]
            expected = exact.index(max(exact))
            winner, receipt = model.predict(query)
            self.assertEqual(winner, expected)
            self.assertTrue(base.verify_receipt(query, winner, receipt))
        with self.assertRaises(AttributeError):
            model.head = np.arange(4)
        with self.assertRaises(ValueError):
            CoordinateArgmax(base, [0] * 8, 4)

    def test_exact_prune(self):
        weights = np.zeros((512, 8), dtype="f")
        weights[1:4, 0] = 10
        base = CertifiedArgmax(weights, np.zeros(8), quotient=False)
        model = CoordinateArgmax(base, np.arange(8), 2, groups=2)
        query = np.ones(8, dtype="f")
        winner, receipt = model.predict(query)
        self.assertEqual(winner, 1)
        self.assertEqual(receipt.evaluated_rows, 3)
        self.assertTrue(base.verify_receipt(query, winner, receipt))

    def test_router_keeps_exact_semantics(self):
        from .coordinate_argmax import LearnedPrefixArgmax

        rng = np.random.default_rng(71)
        weights = rng.normal(size=(120, 9)).astype("f")
        history = rng.normal(size=(16, 9)).astype("f")
        core = CertifiedArgmax(weights, np.zeros(9), quotient=False)
        model = LearnedPrefixArgmax(core, np.arange(9), (2, 4, 6), history)
        for query in rng.normal(size=(12, 9)):
            winner, receipt = model.predict(query)
            self.assertEqual(winner, core.full(query))
            self.assertTrue(core.verify_receipt(query, winner, receipt))
