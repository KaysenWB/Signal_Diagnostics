import unittest

import numpy as np

from scripts.make_demo_data import CLASS_NAMES, SPEED_FACTORS, build_dataset


class DemoDataTests(unittest.TestCase):
    def test_dataset_shape_and_dtype(self):
        fragment_length = 128
        fragments_per_speed = 4
        signals = build_dataset(fragment_length, fragments_per_speed, seed=7)

        self.assertEqual(len(signals), len(CLASS_NAMES))
        expected_length = fragment_length * fragments_per_speed * len(SPEED_FACTORS)
        for signal in signals:
            self.assertEqual(signal.shape, (expected_length,))
            self.assertEqual(signal.dtype, np.float32)
            self.assertTrue(np.isfinite(signal).all())

    def test_generation_is_deterministic(self):
        first = build_dataset(128, 4, seed=42)
        second = build_dataset(128, 4, seed=42)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)

    def test_fault_classes_are_distinct(self):
        signals = build_dataset(128, 4, seed=11)
        pairwise_equal = [
            np.array_equal(signals[left], signals[right])
            for left in range(len(signals))
            for right in range(left + 1, len(signals))
        ]
        self.assertFalse(any(pairwise_equal))


if __name__ == "__main__":
    unittest.main()
