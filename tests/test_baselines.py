import unittest
import numpy as np

from baselines import (
    softmax,
    maximum_softmax_probability,
    predictive_entropy,
)


class BaselineTests(unittest.TestCase):

    def test_softmax_rows_sum_to_one(self):
        logits = np.array([
            [1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0],
        ])
        probs = softmax(logits)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0)

    def test_msp_range(self):
        logits = np.array([
            [1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0],
        ])
        scores = maximum_softmax_probability(logits)

        self.assertTrue(np.all(scores >= 0))
        self.assertTrue(np.all(scores <= 1))

    def test_entropy_nonnegative(self):
        logits = np.array([
            [1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0],
        ])
        entropy = predictive_entropy(logits)

        self.assertTrue(np.all(entropy >= 0))


if __name__ == '__main__':
    unittest.main()