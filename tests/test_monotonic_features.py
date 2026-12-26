from __future__ import annotations

import unittest

from classreg import MonotonicFeatures


class TestMonotonicFeatures(unittest.TestCase):
    def test_argument_has_one_entry_per_feature(self) -> None:
        features = MonotonicFeatures(increasing=(0,), decreasing=(2,))
        self.assertEqual(features.to_estimator_argument(4), [1, 0, -1, 0])

    def test_estimator_parameter_is_none_without_constraints(self) -> None:
        self.assertIsNone(MonotonicFeatures().to_estimator_parameter())
        self.assertFalse(MonotonicFeatures().is_constrained)
        features = MonotonicFeatures(increasing=(1,))
        self.assertIs(features.to_estimator_parameter(), features)

    def test_index_beyond_the_features_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "out of range for 2 features"):
            _ = MonotonicFeatures(decreasing=(2,)).to_estimator_argument(2)

    def test_invalid_indices_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _ = MonotonicFeatures(increasing=(-1,))
        with self.assertRaises(ValueError):
            _ = MonotonicFeatures(increasing=(0,), decreasing=(0,))
        with self.assertRaises(ValueError):
            _ = MonotonicFeatures(increasing=(1, 1))


if __name__ == "__main__":
    _ = unittest.main()
