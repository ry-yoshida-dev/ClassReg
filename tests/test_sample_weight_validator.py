from __future__ import annotations

import unittest

import numpy as np

from classreg.sample_weight_validator import SampleWeightValidator
from classreg.types import FloatArray


class TestValidate(unittest.TestCase):
    def test_valid_weights_pass(self) -> None:
        SampleWeightValidator.validate(np.array([0.0, 1.5, 2.0]), (3,))
        SampleWeightValidator.validate(np.array([1, 0, 3]), (3,))
        SampleWeightValidator.validate(np.zeros(3), (3,))

    def test_invalid_weights_are_rejected(self) -> None:
        cases: dict[str, FloatArray] = {
            "shape": np.ones(3),
            "non-negative": np.array([1.0, -1.0, 1.0, 1.0]),
            "NaN or infinite": np.array([1.0, np.nan, 1.0, 1.0]),
        }
        for message, weights in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                SampleWeightValidator.validate(weights, (4,))
        with self.subTest("infinite"), self.assertRaisesRegex(ValueError, "infinite"):
            SampleWeightValidator.validate(np.array([1.0, np.inf]), (2,))

    def test_non_numeric_weights_are_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "numeric"):
            SampleWeightValidator.validate(np.array(["a", "b"]), (2,))
        with self.assertRaisesRegex(TypeError, "numeric"):
            SampleWeightValidator.validate(np.array([True, False]), (2,))


class TestRequirePositive(unittest.TestCase):
    def test_one_positive_weight_passes(self) -> None:
        SampleWeightValidator.require_positive(np.array([0.0, 0.0, 0.5]))

    def test_all_zero_weights_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            SampleWeightValidator.require_positive(np.zeros(3))


if __name__ == "__main__":
    _ = unittest.main()
