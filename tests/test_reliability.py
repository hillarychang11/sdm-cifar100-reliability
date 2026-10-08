import unittest
import numpy as np
from reliability import (
    choose_threshold,
    accepted_mask,
    classification_report,
    risk_curve,
    ood_metrics,
    centroid_fit,
    centroid_score,
    calibration_bins,
    expected_calibration_error,
)


class ReliabilityTests(unittest.TestCase):
    def test_threshold_does_not_split_ties(self):
        # Splitting the first tie could deceptively claim 100% accuracy.
        policy=choose_threshold([.9,.9,.8],[1,0,1],target=.95,min_accepted=1)
        self.assertIsNone(policy['threshold'])
        self.assertFalse(accepted_mask([.9],policy).any())

    def test_maximum_feasible_coverage_even_if_risk_nonmonotonic(self):
        p=choose_threshold([.9,.8,.7,.6],[1,0,1,1],target=.75,min_accepted=1)
        self.assertEqual(p['calibration_accepted'],4)
        self.assertEqual(p['threshold'],.6)

    def test_threshold_minimum_support(self):
        p=choose_threshold([.9,.8],[1,1],target=.95,min_accepted=3)
        self.assertEqual(p['status'],'unattainable_on_calibration')

    def test_rejections_count_as_recall_misses(self):
        summary,rows,matrix=classification_report(np.array([0,0,1,1]),np.array([0,1,1,0]),[1,0,1,0],2)
        self.assertEqual(summary['accepted_accuracy'],1.)
        self.assertEqual(summary['micro_recall'],.5)
        self.assertEqual(summary['coverage'],.5)
        self.assertEqual(rows[0]['recall'],.5)
        self.assertEqual(matrix.shape,(2,3))
        np.testing.assert_array_equal(matrix[:,-1],[1,1])

    def test_empty_acceptance_accuracy_is_undefined(self):
        summary,_,_=classification_report(np.array([0,1]),np.array([0,1]),[0,0],2)
        self.assertTrue(np.isnan(summary['accepted_accuracy']))
        self.assertEqual(summary['micro_recall'],0.)

    def test_ood_ties_are_neutral_and_fpr95_keeps_ties(self):
        result=ood_metrics([1,1,1],[1,1])
        self.assertEqual(result['auroc_id_positive'],.5)
        self.assertEqual(result['fpr95_ood_acceptance'],1.)
        self.assertEqual(result['achieved_id_tpr'],1.)

    def test_ood_perfect_and_reversed(self):
        self.assertEqual(ood_metrics([3,4],[1,2])['auroc_id_positive'],1.)
        self.assertEqual(ood_metrics([1,2],[3,4])['auroc_id_positive'],0.)

    def test_risk_curve_tie_permutation_invariance(self):
        a=risk_curve([.9,.9,.5],[1,0,1])
        b=risk_curve([.9,.9,.5],[0,1,1])
        np.testing.assert_allclose(a[1],b[1])
        np.testing.assert_allclose(a[1],[.5,.5,1/3])

    def test_centroids_only_use_training_class_means(self):
        c=centroid_fit(np.array([[0.,0.],[2.,0.],[10.,0.]]),np.array([0,0,1]),2)
        np.testing.assert_array_equal(c,[[1,0],[10,0]])
        np.testing.assert_allclose(centroid_score([[2.,0.],[8.,0.]],c),[-1,-2])

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):choose_threshold([],[],.9)
        with self.assertRaises(ValueError):ood_metrics([np.nan],[1])

    def test_perfect_calibration_has_zero_ece(self):
        confidence = np.array([1.0, 1.0, 1.0])
        correct = np.array([1, 1, 1])

        self.assertAlmostEqual(
            expected_calibration_error(confidence, correct),
            0.0
        )


    def test_ece_detects_overconfidence(self):
        confidence = np.array([0.9, 0.9])
        correct = np.array([1, 0])

        # Both examples are in the same bin:
        # confidence = 0.9, observed accuracy = 0.5
        self.assertAlmostEqual(
            expected_calibration_error(
                confidence,
                correct,
                n_bins=10
            ),
            0.4
        )


    def test_calibration_bins_include_confidence_one(self):
        rows = calibration_bins(
            np.array([1.0]),
            np.array([1]),
            n_bins=10
        )

        self.assertEqual(rows[-1]['count'], 1)
        self.assertEqual(rows[-1]['mean_confidence'], 1.0)
        self.assertEqual(rows[-1]['accuracy'], 1.0)


    def test_invalid_calibration_confidence_raises(self):
        with self.assertRaises(ValueError):
            expected_calibration_error(
                np.array([1.2]),
                np.array([1])
            )

    


if __name__=='__main__':unittest.main()
