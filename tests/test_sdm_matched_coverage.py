import unittest
import numpy as np

from sdm_matched_coverage import (
    _nll,
    confidence_from_logits,
    fit_temperature,
    restrict_logits,
    selective_metrics,
    threshold_for_count,
)


class SDMMatchedCoverageTests(unittest.TestCase):

    def test_restrict_logits_and_remap_labels(self):
        logits = np.arange(30).reshape(3, 10)
        labels = np.array([2, 7, 4])

        mask, restricted, local = restrict_logits(
            logits, labels, [2, 4, 7]
        )

        np.testing.assert_array_equal(mask, [True, True, True])
        self.assertEqual(restricted.shape, (3, 3))
        np.testing.assert_array_equal(local, [0, 2, 1])

    def test_temperature_is_positive_and_does_not_increase_nll(self):
        logits = np.array([
            [6.0, 0.0],
            [6.0, 0.0],
            [6.0, 0.0],
            [0.0, 6.0],
        ])
        labels = np.array([0, 0, 1, 1])

        temperature = fit_temperature(logits, labels)

        self.assertTrue(np.isfinite(temperature))
        self.assertGreater(temperature, 0)
        self.assertLessEqual(
            _nll(logits, labels, temperature),
            _nll(logits, labels, 1.0) + 1e-8,
        )

    def test_confidence_shape(self):
        logits = np.array([[2.0, 0.0], [0.0, 3.0]])
        predictions, confidence = confidence_from_logits(logits)

        np.testing.assert_array_equal(predictions, [0, 1])
        self.assertEqual(confidence.shape, (2,))
        self.assertTrue(np.all((confidence >= 0) & (confidence <= 1)))

    def test_threshold_matches_count_without_ties(self):
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])

        threshold, count = threshold_for_count(scores, 3)

        self.assertEqual(count, 3)
        self.assertEqual(np.count_nonzero(scores >= threshold), 3)

    def test_selective_metrics(self):
        labels = np.array([0, 1, 0, 1])
        predictions = np.array([0, 1, 1, 1])
        accepted = np.array([True, True, False, False])

        result = selective_metrics(labels, predictions, accepted)

        self.assertEqual(result["accepted"], 2)
        self.assertAlmostEqual(result["coverage"], 0.5)
        self.assertAlmostEqual(result["accepted_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
