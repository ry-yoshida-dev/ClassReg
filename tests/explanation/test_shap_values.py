from __future__ import annotations

import unittest

import numpy as np
import shap

from classreg import FeatureImportance
from classreg.explanation import ShapValues
from classreg.types import FloatArray


def _values(num_outputs: int) -> ShapValues:
    values: FloatArray = (
        np.arange(2 * 3 * num_outputs, dtype=np.float64).reshape(2, 3, num_outputs)
        - 4.0
    )
    return ShapValues(
        values=values,
        base_values=np.zeros((2, num_outputs)),
        data=np.ones((2, 3)),
        feature_names=("a", "b", "c"),
        output_names=tuple(f"class{position}" for position in range(num_outputs)),
    )


class TestShapValues(unittest.TestCase):
    def test_selects_the_only_output_by_default(self) -> None:
        explanation: ShapValues = _values(num_outputs=1)
        np.testing.assert_array_equal(
            explanation.get_output_values(), explanation.values[:, :, 0]
        )

    def test_requires_an_output_name_with_several_outputs(self) -> None:
        explanation: ShapValues = _values(num_outputs=2)
        with self.assertRaises(ValueError):
            _ = explanation.get_output_values()
        with self.assertRaises(KeyError):
            _ = explanation.get_output_values("missing")
        np.testing.assert_array_equal(
            explanation.get_output_values("class1"), explanation.values[:, :, 1]
        )

    def test_feature_importance_is_mean_absolute_value(self) -> None:
        explanation: ShapValues = _values(num_outputs=1)
        importance: FeatureImportance = explanation.compute_feature_importance()
        np.testing.assert_allclose(
            importance.mean, np.abs(explanation.values[:, :, 0]).mean(axis=0)
        )
        self.assertEqual(importance.num_observations, 2)
        self.assertIn("class0", importance.measure)

    def test_converts_one_output_to_a_shap_explanation(self) -> None:
        explanation: ShapValues = _values(num_outputs=2)
        converted: shap.Explanation = explanation.to_explanation("class1")
        np.testing.assert_array_equal(converted.values, explanation.values[:, :, 1])
        np.testing.assert_array_equal(
            converted.base_values, explanation.base_values[:, 1]
        )
        self.assertEqual(converted.feature_names, ["a", "b", "c"])

    def test_arrays_are_read_only(self) -> None:
        explanation: ShapValues = _values(num_outputs=1)
        with self.assertRaises(ValueError):
            explanation.values[0, 0, 0] = 1.0

    def test_rejects_inconsistent_shapes(self) -> None:
        with self.assertRaises(ValueError):
            _ = ShapValues(
                values=np.zeros((2, 3)),
                base_values=np.zeros((2, 1)),
                data=np.zeros((2, 3)),
                feature_names=("a", "b", "c"),
                output_names=("y",),
            )
        with self.assertRaises(ValueError):
            _ = ShapValues(
                values=np.zeros((2, 3, 1)),
                base_values=np.zeros((3, 1)),
                data=np.zeros((2, 3)),
                feature_names=("a", "b", "c"),
                output_names=("y",),
            )
        with self.assertRaises(ValueError):
            _ = ShapValues(
                values=np.zeros((2, 3, 1)),
                base_values=np.zeros((2, 1)),
                data=np.zeros((2, 3)),
                feature_names=("a", "a", "c"),
                output_names=("y",),
            )


if __name__ == "__main__":
    _ = unittest.main()
