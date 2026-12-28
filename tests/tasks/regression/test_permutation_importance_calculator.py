from __future__ import annotations

import unittest

import numpy as np
from array_type import NumericArray
from numpy.typing import NDArray
from sklearn.exceptions import NotFittedError

from classreg.tasks.regression import (
    EvaluationReport,
    FeatureImportance,
    LinearRegressionParameters,
    PermutationImportanceCalculator,
    RegressionEvaluator,
    RegressionMetric,
    RegressionMetricValues,
    RegressionProcessor,
    SplitterConfig,
    SplitterMethod,
)
from tests.tasks.regression.helpers import linear_data


def _fitted_linear_model() -> tuple[
    RegressionProcessor, NumericArray, NDArray[np.float64]
]:
    X, y = linear_data()
    processor: RegressionProcessor = LinearRegressionParameters().build_processor()
    processor.fit(X, y)
    return processor, X, y


class TestPermutationImportanceOnProcessor(unittest.TestCase):
    def test_ranks_features_by_their_coefficient(self) -> None:
        processor, X, y = _fitted_linear_model()
        importance: FeatureImportance = PermutationImportanceCalculator(
            RegressionMetric.R2, feature_names=("a", "b", "c")
        ).compute(processor, X, y)
        self.assertEqual(importance.get_ranking(), ("a", "b", "c"))
        self.assertEqual(importance.num_observations, 5)
        self.assertEqual(importance.measure, "permutation importance (r2)")

    def test_importance_is_positive_for_lower_is_better_metrics(self) -> None:
        processor, X, y = _fitted_linear_model()
        importance: FeatureImportance = PermutationImportanceCalculator(
            RegressionMetric.RMSE
        ).compute(processor, X, y)
        self.assertTrue(np.all(importance.mean > 0.0))

    def test_irrelevant_feature_has_no_importance(self) -> None:
        X, y = linear_data()
        noisy: NumericArray = np.column_stack(
            [X, np.random.default_rng(1).standard_normal(len(X))]
        )
        processor: RegressionProcessor = LinearRegressionParameters().build_processor()
        processor.fit(noisy, y)
        importance: FeatureImportance = PermutationImportanceCalculator(
            RegressionMetric.R2
        ).compute(processor, noisy, y)
        self.assertEqual(importance.get_ranking()[-1], "x3")
        self.assertLess(abs(importance.get_mean("x3")), 1e-3)

    def test_same_seed_gives_same_result(self) -> None:
        processor, X, y = _fitted_linear_model()
        settings: PermutationImportanceCalculator[RegressionMetricValues] = (
            PermutationImportanceCalculator(
                RegressionMetric.MAE, n_repeats=3, random_state=7
            )
        )
        np.testing.assert_array_equal(
            settings.compute(processor, X, y).observations,
            settings.compute(processor, X, y).observations,
        )

    def test_does_not_modify_the_input(self) -> None:
        processor, X, y = _fitted_linear_model()
        original: NumericArray = X.copy()
        _ = PermutationImportanceCalculator(RegressionMetric.R2).compute(
            processor, X, y
        )
        np.testing.assert_array_equal(X, original)

    def test_undefined_metric_raises(self) -> None:
        processor, X, _ = _fitted_linear_model()
        with self.assertRaises(ValueError):
            _ = PermutationImportanceCalculator(RegressionMetric.R2).compute(
                processor, X, np.ones(len(X))
            )

    def test_feature_name_count_must_match(self) -> None:
        processor, X, y = _fitted_linear_model()
        with self.assertRaises(ValueError):
            _ = PermutationImportanceCalculator(
                RegressionMetric.R2, feature_names=("a",)
            ).compute(processor, X, y)

    def test_unfitted_processor_raises(self) -> None:
        X, y = linear_data()
        with self.assertRaises(NotFittedError):
            _ = PermutationImportanceCalculator(RegressionMetric.R2).compute(
                LinearRegressionParameters().build_processor(), X, y
            )

    def test_rejects_invalid_settings(self) -> None:
        with self.assertRaises(ValueError):
            _ = PermutationImportanceCalculator(RegressionMetric.R2, n_repeats=0)
        with self.assertRaises(TypeError):
            _ = PermutationImportanceCalculator(RegressionMetric.R2, n_repeats=True)


class TestPermutationImportanceInEvaluation(unittest.TestCase):
    def test_pools_every_fold_and_repeat(self) -> None:
        X, y = linear_data()
        report: EvaluationReport[RegressionMetricValues] = (
            RegressionEvaluator().evaluate(
                LinearRegressionParameters(),
                X,
                y,
                importance_calculator=PermutationImportanceCalculator(
                    RegressionMetric.R2, n_repeats=2
                ),
            )
        )
        importance: FeatureImportance = report.get_feature_importance()
        self.assertEqual(importance.num_observations, 5 * 2)
        self.assertEqual(importance.get_ranking(), ("x0", "x1", "x2"))
        for fold in report.model.folds:
            self.assertIsNotNone(fold.feature_importance)

    def test_report_without_importance_raises(self) -> None:
        X, y = linear_data()
        report: EvaluationReport[RegressionMetricValues] = (
            RegressionEvaluator().evaluate(LinearRegressionParameters(), X, y)
        )
        self.assertIsNone(report.model.feature_importance)
        with self.assertRaises(ValueError):
            _ = report.get_feature_importance()

    def test_metric_undefined_in_every_fold_leaves_importance_out(self) -> None:
        X, y = linear_data(num_samples=10)
        report: EvaluationReport[RegressionMetricValues] = RegressionEvaluator(
            splitter=SplitterConfig(SplitterMethod.LEAVE_ONE_OUT)
        ).evaluate(
            LinearRegressionParameters(),
            X,
            y,
            importance_calculator=PermutationImportanceCalculator(RegressionMetric.R2),
        )
        self.assertIsNone(report.model.feature_importance)
        self.assertTrue(report.model.is_defined(RegressionMetric.RMSE))
        with self.assertRaises(ValueError):
            _ = report.get_feature_importance()


if __name__ == "__main__":
    _ = unittest.main()
