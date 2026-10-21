import unittest
import numpy as np

from phase3_hierarchy import (
    cifar100_hierarchy,
    superclass_diagnostics,
)


class Phase3HierarchyTests(unittest.TestCase):

    def test_superclass_diagnostics_counts_within_and_cross_errors(self):
        # Fine classes 0,1 belong to superclass 0.
        # Fine classes 2,3 belong to superclass 1.
        mapping = np.zeros(100, dtype=np.int64)
        mapping[0] = 0
        mapping[1] = 0
        mapping[2] = 1
        mapping[3] = 1

        labels = np.array([0, 0, 2, 2])
        predictions = np.array([0, 1, 3, 0])

        summary, matrix = superclass_diagnostics(
            labels,
            predictions,
            mapping,
        )

        # Example 1: 0 -> 0, correct fine class
        # Example 2: 0 -> 1, wrong fine class but same superclass
        # Example 3: 2 -> 3, wrong fine class but same superclass
        # Example 4: 2 -> 0, wrong fine class and wrong superclass
        self.assertAlmostEqual(summary['fine_accuracy'], 0.25)
        self.assertAlmostEqual(summary['superclass_accuracy'], 0.75)

        self.assertEqual(summary['fine_errors'], 3)
        self.assertEqual(summary['within_superclass_errors'], 2)
        self.assertEqual(summary['cross_superclass_errors'], 1)

        self.assertAlmostEqual(
            summary['within_superclass_error_rate'],
            2 / 3,
        )
        self.assertAlmostEqual(
            summary['cross_superclass_error_rate'],
            1 / 3,
        )

        self.assertEqual(matrix.shape, (20, 20))
        self.assertEqual(matrix[0, 0], 2)
        self.assertEqual(matrix[1, 1], 1)
        self.assertEqual(matrix[1, 0], 1)


    def test_superclass_diagnostics_all_correct(self):
        mapping = np.repeat(np.arange(20), 5)

        labels = np.array([0, 5, 10, 15])
        predictions = labels.copy()

        summary, matrix = superclass_diagnostics(
            labels,
            predictions,
            mapping,
        )

        self.assertEqual(summary['fine_accuracy'], 1.0)
        self.assertEqual(summary['superclass_accuracy'], 1.0)
        self.assertEqual(summary['fine_errors'], 0)
        self.assertEqual(summary['within_superclass_errors'], 0)
        self.assertEqual(summary['cross_superclass_errors'], 0)
        self.assertEqual(summary['within_superclass_error_rate'], 0.0)
        self.assertEqual(summary['cross_superclass_error_rate'], 0.0)

        self.assertEqual(matrix.sum(), len(labels))


    def test_superclass_diagnostics_rejects_bad_mapping_shape(self):
        labels = np.array([0, 1])
        predictions = np.array([0, 1])

        with self.assertRaises(ValueError):
            superclass_diagnostics(
                labels,
                predictions,
                np.zeros(99, dtype=np.int64),
            )


    def test_superclass_diagnostics_rejects_invalid_prediction(self):
        mapping = np.repeat(np.arange(20), 5)

        labels = np.array([0, 1])
        predictions = np.array([0, 100])

        with self.assertRaises(ValueError):
            superclass_diagnostics(
                labels,
                predictions,
                mapping,
            )


    def test_cifar100_hierarchy_has_20_groups_of_5(self):
        # Synthetic official-style setup:
        # each block of 5 fine classes maps to one coarse class.
        fine_labels = np.tile(np.arange(100), 500)
        coarse_for_fine = np.repeat(np.arange(20), 5)
        coarse_labels = coarse_for_fine[fine_labels]

        mapping, groups = cifar100_hierarchy(
            fine_labels,
            coarse_labels,
        )

        self.assertEqual(mapping.shape, (100,))
        self.assertEqual(len(groups), 20)
        self.assertTrue(all(len(group) == 5 for group in groups))

        np.testing.assert_array_equal(
            mapping,
            coarse_for_fine,
        )


if __name__ == '__main__':
    unittest.main()