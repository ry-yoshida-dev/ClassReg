from __future__ import annotations

import unittest

import numpy as np
from array_type import FloatArray, NumericArray
from numpy.typing import NDArray

from classreg.tasks.regression import (
    EvaluationReport,
    GaussianProcessParameters,
    KNearestNeighborsParameters,
    LinearRegressionParameters,
    ModelComparison,
    PermutationImportanceCalculator,
    RegressionDataset,
    RegressionEvaluator,
    RegressionMethod,
    RegressionMethodConfig,
    RegressionMetric,
    RegressionMetricValues,
    RegressionProcessor,
    RidgeParameters,
    SampleWeightScope,
    SplitterConfig,
    SplitterMethod,
    StackingParameters,
)
from classreg.tasks.regression.types import GroupArray, TargetArray
from tests.tasks.regression.helpers import linear_data
from tests.tasks.regression.test_processors import ALL_PARAMETERS

_PREDEFINED_FOLDS: SplitterConfig = SplitterConfig(SplitterMethod.PREDEFINED)
"""Splitter that tests each group named by ``groups`` in turn."""


def _integer_weights(num_samples: int) -> NDArray[np.int64]:
    rng: np.random.Generator = np.random.default_rng(1)
    return rng.integers(1, 4, size=num_samples)


def _read(metric: RegressionMetric, metrics: RegressionMetricValues) -> float:
    value: float | None = metric.read_from(metrics)
    assert value is not None
    return value


def _two_regimes() -> tuple[NumericArray, TargetArray, FloatArray]:
    """Return a slope-1 regime and a slope-3 regime, the second weighted to 0."""
    x: FloatArray = np.linspace(0.0, 1.0, 40)
    features: NumericArray = np.concatenate([x, x]).reshape(-1, 1)
    targets: TargetArray = np.concatenate([x, 3.0 * x])
    weights: FloatArray = np.concatenate([np.ones(40), np.zeros(40)])
    return features, targets, weights


class TestDataset(unittest.TestCase):
    def test_subset_selects_weights(self) -> None:
        X, y = linear_data(num_samples=10)
        weights: FloatArray = np.arange(1.0, 11.0)
        subset: RegressionDataset = RegressionDataset(
            X=X, y=y, sample_weight=weights
        ).subset(np.array([2, 5], dtype=np.intp))
        assert subset.sample_weight is not None
        np.testing.assert_array_equal(subset.sample_weight, [3.0, 6.0])

    def test_all_zero_weights_are_valid_data(self) -> None:
        X, y = linear_data(num_samples=4)
        dataset: RegressionDataset = RegressionDataset(
            X=X, y=y, sample_weight=np.zeros(4)
        )
        assert dataset.sample_weight is not None
        np.testing.assert_array_equal(dataset.sample_weight, np.zeros(4))

    def test_invalid_weights_are_rejected(self) -> None:
        X, y = linear_data(num_samples=4)
        cases: dict[str, FloatArray] = {
            "shape": np.ones(3),
            "non-negative": np.array([1.0, -1.0, 1.0, 1.0]),
            "infinite": np.array([1.0, np.nan, 1.0, 1.0]),
        }
        for message, weights in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                _ = RegressionDataset(X=X, y=y, sample_weight=weights)
        with self.assertRaisesRegex(TypeError, "numeric"):
            _ = RegressionDataset(
                X=X, y=y, sample_weight=np.array(["a", "b", "c", "d"])
            )


class TestProcessor(unittest.TestCase):
    def test_integer_weights_match_duplicated_samples(self) -> None:
        X, y = linear_data(num_samples=30, noise_scale=0.5)
        weights: NDArray[np.int64] = _integer_weights(30)
        weighted: RegressionProcessor = RidgeParameters().build_processor()
        weighted.fit(X, y, weights)
        duplicated: RegressionProcessor = RidgeParameters().build_processor()
        duplicated.fit(np.repeat(X, weights, axis=0), np.repeat(y, weights))
        np.testing.assert_allclose(
            weighted.predict(X), duplicated.predict(X), rtol=1e-6, atol=1e-6
        )

    def test_zero_weight_samples_do_not_shape_the_fit(self) -> None:
        X, y, weights = _two_regimes()
        processor: RegressionProcessor = LinearRegressionParameters().build_processor()
        processor.fit(X, y, weights)
        np.testing.assert_allclose(processor.predict(np.array([[1.0]])), [1.0])

    def test_all_zero_weights_cannot_be_fitted(self) -> None:
        X, y = linear_data(num_samples=10)
        processor: RegressionProcessor = RidgeParameters().build_processor()
        with self.assertRaisesRegex(ValueError, "positive"):
            processor.fit(X, y, np.zeros(10))

    def test_support_is_reported_and_enforced(self) -> None:
        X, y = linear_data(num_samples=20)
        supported: RegressionProcessor = RidgeParameters().build_processor()
        unsupported: RegressionProcessor = (
            KNearestNeighborsParameters().build_processor()
        )
        self.assertTrue(supported.is_sample_weight_supported)
        self.assertFalse(unsupported.is_sample_weight_supported)
        with self.assertRaisesRegex(ValueError, "does not support sample_weight"):
            unsupported.fit(X, y, np.ones(20))

    def test_support_matches_what_fit_accepts(self) -> None:
        X, y = linear_data(num_samples=40)
        positive_y: TargetArray = y - y.min() + 1.0
        weights: FloatArray = np.ones(40)
        for parameters in ALL_PARAMETERS:
            with self.subTest(parameters=type(parameters).__name__):
                processor: RegressionProcessor = parameters.build_processor()
                if processor.is_sample_weight_supported:
                    processor.fit(X, positive_y, weights)
                else:
                    with self.assertRaisesRegex(ValueError, "sample_weight"):
                        processor.fit(X, positive_y, weights)

    def test_ensembles_of_pipelines_are_unsupported(self) -> None:
        processor: RegressionProcessor = StackingParameters(
            estimators={
                "ridge": RegressionMethodConfig(RegressionMethod.RIDGE),
                "linear": RegressionMethodConfig(RegressionMethod.LINEAR_REGRESSION),
            }
        ).build_processor()
        self.assertFalse(processor.is_sample_weight_supported)

    def test_every_method_can_be_evaluated_with_weights(self) -> None:
        X, y = linear_data(num_samples=30)
        processor: RegressionProcessor = GaussianProcessParameters().build_processor()
        processor.fit(X, y)
        metrics: RegressionMetricValues = processor.evaluate(X, y, np.ones(30))
        self.assertEqual(metrics, processor.evaluate(X, y))


class TestMetrics(unittest.TestCase):
    def test_integer_weights_match_duplicated_samples(self) -> None:
        rng: np.random.Generator = np.random.default_rng(0)
        y_true: FloatArray = rng.uniform(1.0, 5.0, size=25)
        y_pred: FloatArray = y_true + rng.normal(size=25)
        weights: NDArray[np.int64] = _integer_weights(25)
        weighted: RegressionMetricValues = RegressionMetricValues.compute(
            y_true, y_pred, weights
        )
        duplicated: RegressionMetricValues = RegressionMetricValues.compute(
            np.repeat(y_true, weights), np.repeat(y_pred, weights)
        )
        for metric in RegressionMetric:
            if metric is RegressionMetric.MEDIAN_ABSOLUTE_ERROR:
                continue
            with self.subTest(metric.value):
                self.assertAlmostEqual(
                    _read(metric, weighted), _read(metric, duplicated)
                )
        self.assertEqual(weighted.max_error, duplicated.max_error)
        self.assertEqual(weighted.num_samples, 25)

    def test_zero_weight_samples_are_left_out(self) -> None:
        y_true: FloatArray = np.array([1.0, 2.0, 3.0, 0.0])
        y_pred: FloatArray = np.array([1.5, 2.0, 3.0, 100.0])
        weighted: RegressionMetricValues = RegressionMetricValues.compute(
            y_true, y_pred, np.array([1.0, 1.0, 1.0, 0.0])
        )
        self.assertEqual(
            weighted, RegressionMetricValues.compute(y_true[:3], y_pred[:3])
        )
        self.assertIsNotNone(weighted.mape)


class TestMetricValidation(unittest.TestCase):
    def test_invalid_weights_are_rejected(self) -> None:
        y_true: FloatArray = np.array([1.0, 2.0, 3.0])
        y_pred: FloatArray = np.array([1.0, 2.0, 4.0])
        cases: dict[str, FloatArray] = {
            "shape": np.ones(2),
            "non-negative": np.array([1.0, -1.0, 1.0]),
            "infinite": np.array([1.0, np.nan, 1.0]),
            "positive": np.zeros(3),
        }
        for message, weights in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                _ = RegressionMetricValues.compute(y_true, y_pred, weights)


def _fold_without_test_weight() -> tuple[
    NumericArray, TargetArray, FloatArray, GroupArray
]:
    """Return data and test folds whose first test fold has only zero weights."""
    X, y = linear_data(num_samples=20)
    weights: FloatArray = np.ones(20)
    weights[:10] = 0.0
    folds: GroupArray = np.repeat(np.array([0, 1], dtype=np.int64), 10)
    return X, y, weights, folds


class TestEvaluator(unittest.TestCase):
    def test_fold_without_test_weight_is_rejected_before_training(self) -> None:
        X, y, weights, folds = _fold_without_test_weight()
        evaluator: RegressionEvaluator = RegressionEvaluator(splitter=_PREDEFINED_FOLDS)
        with self.assertRaisesRegex(ValueError, "fold 0 cannot be measured"):
            _ = evaluator.evaluate(
                RidgeParameters(), X, y, sample_weight=weights, groups=folds
            )

    def test_fold_without_train_weight_is_rejected_before_training(self) -> None:
        X, y, weights, folds = _fold_without_test_weight()
        evaluator: RegressionEvaluator = RegressionEvaluator(
            splitter=_PREDEFINED_FOLDS, sample_weight_scope=SampleWeightScope.TRAINING
        )
        with self.assertRaisesRegex(ValueError, "fold 1 cannot be trained on"):
            _ = evaluator.compare(
                {"ridge": RidgeParameters()},
                X,
                y,
                sample_weight=weights,
                groups=folds,
            )

    def test_training_scope_measures_fold_without_test_weight(self) -> None:
        X, y = linear_data(num_samples=30)
        weights: FloatArray = np.ones(30)
        weights[:10] = 0.0
        folds: GroupArray = np.repeat(np.array([0, 1, 2], dtype=np.int64), 10)
        evaluator: RegressionEvaluator = RegressionEvaluator(
            splitter=_PREDEFINED_FOLDS,
            sample_weight_scope=SampleWeightScope.TRAINING,
        )
        report: EvaluationReport[RegressionMetricValues] = evaluator.evaluate(
            RidgeParameters(), X, y, sample_weight=weights, groups=folds
        )
        self.assertEqual(report.model.folds[0].test_metrics.num_samples, 10)

    def test_weights_shape_training_and_metrics(self) -> None:
        X, y, weights = _two_regimes()
        report: EvaluationReport[RegressionMetricValues] = (
            RegressionEvaluator().evaluate(
                LinearRegressionParameters(), X, y, sample_weight=weights
            )
        )
        self.assertAlmostEqual(
            report.model.summarize(RegressionMetric.RMSE).mean, 0.0, places=6
        )

    def test_training_scope_measures_every_sample_equally(self) -> None:
        X, y, weights = _two_regimes()
        evaluator: RegressionEvaluator = RegressionEvaluator(
            sample_weight_scope=SampleWeightScope.TRAINING
        )
        report: EvaluationReport[RegressionMetricValues] = evaluator.evaluate(
            LinearRegressionParameters(), X, y, sample_weight=weights
        )
        self.assertGreater(report.model.summarize(RegressionMetric.RMSE).mean, 0.1)
        for fold in report.model.folds:
            self.assertEqual(fold.test_metrics.num_samples, 16)

    def test_unsupported_candidate_is_rejected_before_training(self) -> None:
        X, y = linear_data(num_samples=20)
        with self.assertRaisesRegex(ValueError, "'knn' does not support"):
            _ = RegressionEvaluator().compare(
                {"ridge": RidgeParameters(), "knn": KNearestNeighborsParameters()},
                X,
                y,
                sample_weight=np.ones(20),
            )

    def test_compare_ranks_on_weighted_metrics(self) -> None:
        X, y, weights = _two_regimes()
        comparison: ModelComparison[RegressionMetricValues] = (
            RegressionEvaluator().compare(
                {"linear": LinearRegressionParameters(), "ridge": RidgeParameters()},
                X,
                y,
                sample_weight=weights,
            )
        )
        self.assertEqual(comparison.best.name, "linear")

    def test_permutation_importance_uses_weights(self) -> None:
        X, y = linear_data(num_samples=60)
        processor: RegressionProcessor = LinearRegressionParameters().build_processor()
        processor.fit(X, y)
        importance_calculator: PermutationImportanceCalculator[
            RegressionMetricValues
        ] = PermutationImportanceCalculator(RegressionMetric.RMSE)
        unweighted: FloatArray = importance_calculator.compute(
            processor, X, y
        ).observations
        np.testing.assert_allclose(
            importance_calculator.compute(processor, X, y, np.ones(60)).observations,
            unweighted,
        )
        half: FloatArray = np.concatenate([np.ones(30), np.zeros(30)])
        self.assertFalse(
            np.allclose(
                importance_calculator.compute(processor, X, y, half).observations,
                unweighted,
            )
        )


if __name__ == "__main__":
    _ = unittest.main()
