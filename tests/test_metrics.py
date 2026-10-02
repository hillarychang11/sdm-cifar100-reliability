import unittest
import numpy as np

from metrics import risk_coverage_curve, aurc


class MetricsTests(unittest.TestCase):

    def test_coverage_increases_to_one(self):
        scores = np.array([0.9, 0.8, 0.7, 0.6])
        correct = np.array([True, True, False, False])

        coverage, risk = risk_coverage_curve(scores, correct)

        np.testing.assert_allclose(
            coverage,
            np.array([0.25, 0.50, 0.75, 1.00])
        )

        self.assertAlmostEqual(coverage[-1], 1.0)

    def test_risk_is_between_zero_and_one(self):
        scores = np.array([0.9, 0.8, 0.7, 0.6])
        correct = np.array([True, False, True, False])

        _, risk = risk_coverage_curve(scores, correct)

        self.assertTrue(np.all(risk >= 0))
        self.assertTrue(np.all(risk <= 1))

    def test_perfect_ranking_beats_bad_ranking(self):
        correct = np.array([True, True, False, False])

        good_scores = np.array([0.9, 0.8, 0.2, 0.1])
        bad_scores = np.array([0.1, 0.2, 0.8, 0.9])

        good_aurc = aurc(good_scores, correct)
        bad_aurc = aurc(bad_scores, correct)

        self.assertLess(good_aurc, bad_aurc)

    def test_all_correct_has_zero_risk(self):
        scores = np.array([0.9, 0.8, 0.7])
        correct = np.array([True, True, True])

        _, risk = risk_coverage_curve(scores, correct)

        np.testing.assert_allclose(risk, 0.0)

    def test_aurc_is_nonnegative(self):
        scores = np.array([0.9, 0.4, 0.7, 0.2])
        correct = np.array([True, False, True, False])

        value = aurc(scores, correct)

        self.assertGreaterEqual(value, 0.0)


if __name__ == '__main__':
    unittest.main()