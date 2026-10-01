import unittest
import numpy as np

from temperature_scaling import TemperatureScaler


class TemperatureScalingTests(unittest.TestCase):

    def test_temperature_is_positive(self):
        logits = np.array([
            [4.0, 1.0, 0.0],
            [1.0, 3.0, 0.0],
            [0.0, 1.0, 4.0],
        ])
        labels = np.array([0, 1, 2])

        scaler = TemperatureScaler().fit(logits, labels)

        self.assertGreater(scaler.temperature, 0)

    def test_probabilities_sum_to_one(self):
        logits = np.array([
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 2.0],
        ])

        scaler = TemperatureScaler()
        probs = scaler.predict_proba(logits)

        np.testing.assert_allclose(
            probs.sum(axis=1),
            np.ones(2),
            atol=1e-10
        )

    def test_transform_preserves_prediction(self):
        logits = np.array([
            [4.0, 2.0, 1.0],
            [1.0, 5.0, 3.0],
        ])

        scaler = TemperatureScaler()
        scaler.temperature = 2.0

        before = logits.argmax(axis=1)
        after = scaler.transform(logits).argmax(axis=1)

        np.testing.assert_array_equal(before, after)


if __name__ == '__main__':
    unittest.main()