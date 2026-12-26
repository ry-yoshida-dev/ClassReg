from __future__ import annotations

import unittest

import numpy as np
from array_type import FloatArray, NumericArray
from numpy.typing import NDArray
from sklearn.exceptions import NotFittedError

from classreg.explanation import ShapExplainer, ShapValues
from classreg.tasks import classification, regression


def _regression_data(num_features: int) -> tuple[NumericArray, FloatArray]:
    rng: np.random.Generator = np.random.default_rng(0)
    features: NumericArray = rng.standard_normal((150, num_features))
    return features, 3.0 * features[:, 0] + features[:, 1]


def _assert_additive(
    test: unittest.TestCase, explanation: ShapValues, outputs: FloatArray
) -> None:
    test.assertEqual(explanation.values.shape[2], outputs.shape[1])
    np.testing.assert_allclose(
        explanation.values.sum(axis=1) + explanation.base_values, outputs, atol=1e-8
    )


class TestShapExplainerOnRegression(unittest.TestCase):
    def test_exact_values_add_up_to_predictions(self) -> None:
        X, y = _regression_data(num_features=3)
        processor: regression.RegressionProcessor = regression.RandomForestParameters(
            n_estimators=10
        ).build_processor()
        processor.fit(X, y)
        explanation: ShapValues = ShapExplainer(background_size=30).explain(
            processor, X[:8], X
        )
        self.assertEqual(explanation.values.shape, (8, 3, 1))
        self.assertEqual(explanation.output_names, ("prediction",))
        _assert_additive(self, explanation, processor.compute_outputs(X[:8]))

    def test_permutation_values_add_up_and_rank_the_signal_first(self) -> None:
        X, y = _regression_data(num_features=12)
        processor: regression.RegressionProcessor = (
            regression.LinearRegressionParameters().build_processor()
        )
        processor.fit(X, y)
        names: tuple[str, ...] = tuple(f"f{position}" for position in range(12))
        explanation: ShapValues = ShapExplainer(
            background_size=20, feature_names=names
        ).explain(processor, X[:5], X)
        _assert_additive(self, explanation, processor.compute_outputs(X[:5]))
        ranking: tuple[str, ...] = (
            explanation.compute_feature_importance().get_ranking()
        )
        self.assertEqual(ranking[:2], ("f0", "f1"))

    def test_same_seed_gives_same_values(self) -> None:
        X, y = _regression_data(num_features=12)
        processor: regression.RegressionProcessor = regression.RandomForestParameters(
            n_estimators=5
        ).build_processor()
        processor.fit(X, y)
        explainer: ShapExplainer = ShapExplainer(background_size=10, random_state=3)
        np.testing.assert_array_equal(
            explainer.explain(processor, X[:3], X).values,
            explainer.explain(processor, X[:3], X).values,
        )

    def test_rejects_mismatched_inputs(self) -> None:
        X, y = _regression_data(num_features=3)
        processor: regression.RegressionProcessor = (
            regression.LinearRegressionParameters().build_processor()
        )
        processor.fit(X, y)
        with self.assertRaises(ValueError):
            _ = ShapExplainer().explain(processor, X[:2], X[:, :2])
        with self.assertRaises(ValueError):
            _ = ShapExplainer().explain(processor, X[:, 0], X)
        with self.assertRaises(ValueError):
            _ = ShapExplainer(feature_names=("a",)).explain(processor, X[:2], X)

    def test_unfitted_processor_raises(self) -> None:
        X, _ = _regression_data(num_features=3)
        with self.assertRaises(NotFittedError):
            _ = ShapExplainer().explain(
                regression.LinearRegressionParameters().build_processor(), X[:2], X
            )

    def test_rejects_invalid_settings(self) -> None:
        with self.assertRaises(ValueError):
            _ = ShapExplainer(background_size=0)
        with self.assertRaises(TypeError):
            _ = ShapExplainer(background_size=True)


class TestShapExplainerOnClassification(unittest.TestCase):
    def _data(self) -> tuple[NumericArray, NDArray[np.str_]]:
        rng: np.random.Generator = np.random.default_rng(0)
        features: NumericArray = rng.standard_normal((120, 3))
        labels: NDArray[np.str_] = np.where(features[:, 2] > 0, "yes", "no")
        return features, labels

    def test_explains_each_class_probability(self) -> None:
        X, y = self._data()
        processor: classification.ClassificationProcessor = (
            classification.LogisticRegressionParameters().build_processor()
        )
        processor.fit(X, y)
        explanation: ShapValues = ShapExplainer().explain(processor, X[:6], X)
        self.assertEqual(explanation.output_names, ("no", "yes"))
        _assert_additive(self, explanation, processor.compute_outputs(X[:6]))
        self.assertEqual(
            explanation.compute_feature_importance("yes").get_ranking()[0], "x2"
        )

    def test_explains_margins(self) -> None:
        X, y = self._data()
        processor: classification.ClassificationProcessor = (
            classification.LinearSVCParameters().build_processor()
        )
        processor.fit(X, y)
        explanation: ShapValues = ShapExplainer().explain(processor, X[:4], X)
        _assert_additive(self, explanation, processor.compute_outputs(X[:4]))


if __name__ == "__main__":
    _ = unittest.main()
