"""Pure metric and cache tests; no model weights or datasets are downloaded."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import convnext_reliability as cr


class ConvNeXtReliabilityTests(unittest.TestCase):
    def test_calibration_partition_is_classwise_disjoint(self):
        labels = np.repeat(np.arange(4), 10)
        fit, policy = cr.calibration_partition(labels, seed=3)
        self.assertEqual(len(fit), 20)
        self.assertEqual(len(policy), 20)
        self.assertEqual(len(np.intersect1d(fit, policy)), 0)
        np.testing.assert_array_equal(np.bincount(labels[fit]), np.full(4, 5))
        np.testing.assert_array_equal(np.bincount(labels[policy]), np.full(4, 5))

    def test_scores_are_four_finite_higher_is_better_columns(self):
        logits = np.array([[5., 0., 0.], [0., 2., 1.]])
        features = np.array([[0., 0.], [2., 0.]])
        centroids = np.array([[0., 0.], [2., 0.], [10., 0.]])
        scores = cr.score_arrays(logits, features, 2.0, centroids)
        self.assertEqual(scores.shape, (2, 4))
        self.assertTrue(np.isfinite(scores).all())
        self.assertGreater(scores[0, 0], scores[1, 0])
        self.assertGreater(scores[0, 3], -10.)

    def test_validation_checks_shapes_and_unique_ids(self):
        arrays = dict(logits=np.zeros((3, 100), np.float32),
                      features=np.zeros((3, 7), np.float32),
                      labels=np.array([0, 1, 2]), ids=np.arange(3))
        cr.validate_arrays(arrays, expected_n=3)
        arrays['ids'] = np.array([0, 0, 2])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            cr.validate_arrays(arrays)

    def test_id_metrics_preserve_calibrated_policy_status_and_recall(self):
        labels = np.tile(np.arange(100), 2)
        predictions = labels.copy()
        predictions[0] = 1
        scores = np.ones((200, 4), dtype=float)
        result = dict(scores=scores, predictions=predictions, labels=labels)
        policies = {method: [dict(target=.9, threshold=1., status='empirical_target_met')]
                    for method in cr.METHODS}
        rows, per_class, curves, matched = cr.analyze_id(result, 'test_clean', 0, policies)
        full = next(row for row in rows if row['method'] == 'all_predictions')
        self.assertEqual(full['accepted_errors'], 1)
        self.assertAlmostEqual(full['overall_accuracy'], .995)
        self.assertEqual(len(per_class), 100 + 100*len(cr.METHODS))
        self.assertEqual(len(curves), 4*min(501, len(labels)))
        self.assertTrue(matched)

    def test_atomic_npz_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'split.npz'
            cr.save_npz_atomic(path, ids=np.arange(4), logits=np.ones((4, 100)))
            loaded = cr.load_npz(path)
            np.testing.assert_array_equal(loaded['ids'], np.arange(4))
            self.assertFalse((Path(tmp) / 'split.npz.tmp').exists())

    def test_stale_feature_cache_is_recomputed_after_protocol_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'train.npz'
            metadata = cache.with_suffix('.json')
            cr.save_npz_atomic(cache, logits=np.zeros((2, 100), np.float32),
                               features=np.zeros((2, 3), np.float32),
                               labels=np.array([0, 1]), ids=np.array([0, 1]))
            metadata.write_text('{"fingerprint":"old-amp-cache"}')
            fresh = dict(logits=np.ones((2, 100), np.float32),
                         features=np.ones((2, 3), np.float32),
                         labels=np.array([0, 1]), ids=np.array([0, 1]))
            with patch.object(cr, 'extract_loader', return_value=fresh) as extract:
                result = cr.cached_extract(None, None, None, cache, 'new-fp32-cache',
                                            feature_dim=3, expected_n=2, use_amp=False)
            extract.assert_called_once()
            np.testing.assert_array_equal(result['features'], fresh['features'])
            self.assertEqual(cr.json.loads(metadata.read_text())['fingerprint'], 'new-fp32-cache')


if __name__ == '__main__':
    unittest.main()
