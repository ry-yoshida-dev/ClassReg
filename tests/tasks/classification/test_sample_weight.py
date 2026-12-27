from __future__ import annotations

import unittest

import numpy as np
from array_type import FloatArray, NumericArray
from numpy.typing import NDArray

from classreg.tasks.classification import (
    ClassificationDataset,
    ClassificationEvaluator,
    ClassificationMethod,
    ClassificationMethodConfig,
    ClassificationMetric,
    ClassificationMetricValues,
    ClassScoreKind,
    ClassScores,
    EvaluationReport,
    KNearestNeighborsParameters,
    LogisticRegressionParameters,
    ModelComparison,
    PermutationImportanceCalculator,
    RandomForestParameters,
    SampleWeightScope,
    VotingParameters,
)
from classreg.tasks.classification.processor import ClassificationProcessor
from classreg.tasks.classification.types import LabelArray
from tests.tasks.classification.helpers import separable_blobs
from tests.tasks.classification.test_all_processors import ALL_PARAMETERS


def _read(metric: ClassificationMetric, metrics: ClassificationMetricValues) -> float:
    value: float | None = metric.read_from(metrics)
    assert value is not None
    return value


def _integer_weights(num_samples: int) -> NDArray[np.int64]:
    rng: np.random.Generator = np.random.default_rng(1)
    return rng.integers(1, 4, size=num_samples)


def _noisy_predictions() -> tuple[LabelArray, LabelArray, ClassScores]:
    rng: np.random.Generator = np.random.default_rng(0)
    y_true: NDArray[np.int64] = rng.integers(0, 3, size=40)
    probabilities: FloatArray = rng.dirichlet(np.ones(3), size=40)
    probabilities[np.arange(40), y_true] += 0.5
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    y_pred: NDArray[np.intp] = np.argmax(probabilities, axis=1)
    scores: ClassScores = ClassScores(
        np.arange(3), probabilities, ClassScoreKind.PROBABILITY
    )
    return y_true, y_pred, scores


def _overlapping_classes() -> tuple[NumericArray, NDArray[np.int64], FloatArray]:
    """Return two overlapping classes where weights favor class 1 near the overlap."""
    rng: np.random.Generator = np.random.default_rng(0)
    features: NumericArray = np.concatenate(
        [rng.normal(0.0, 1.0, (60, 1)), rng.normal(1.0, 1.0, (60, 1))]
    )
    labels: NDArray[np.int64] = np.repeat(np.array([0, 1], dtype=np.int64), 60)
    weights: FloatArray = np.ones(labels.size)
    weights[labels == 1] = 5.0
    return features, labels, weights


def _count_label(labels: LabelArray, label: int) -> int:
    is_match: NDArray[np.bool_] = np.equal(labels, label)
    return int(np.count_nonzero(is_match))


class TestDataset(unittest.TestCase):
    def test_subset_selects_weights(self) -> None:
        X, y = separable_blobs(num_classes=2, num_samples_per_class=3)
        subset: ClassificationDataset = ClassificationDataset(
            X=X, y=y, sample_weight=np.arange(1.0, 7.0)
        ).subset(np.array([0, 4], dtype=np.intp))
        assert subset.sample_weight is not None
        np.testing.assert_array_equal(subset.sample_weight, [1.0, 5.0])


class TestMetrics(unittest.TestCase):
    def test_integer_weights_match_duplicated_samples(self) -> None:
        y_true, y_pred, scores = _noisy_predictions()
        weights: NDArray[np.int64] = _integer_weights(40)
        weighted: ClassificationMetricValues = ClassificationMetricValues.compute(
            y_true, y_pred, scores, weights
        )
        duplicated: ClassificationMetricValues = ClassificationMetricValues.compute(
            np.repeat(y_true, weights),
            np.repeat(y_pred, weights),
            ClassScores(
                scores.classes,
                np.repeat(scores.values, weights, axis=0),
                scores.kind,
            ),
        )
        for metric in ClassificationMetric:
            with self.subTest(metric.value):
                self.assertAlmostEqual(
                    _read(metric, weighted), _read(metric, duplicated)
                )
        for weighted_class, duplicated_class in zip(
            weighted.per_class, duplicated.per_class, strict=True
        ):
            self.assertAlmostEqual(weighted_class.recall, duplicated_class.recall)
            self.assertAlmostEqual(
                weighted_class.roc_auc or 0.0, duplicated_class.roc_auc or 0.0
            )

    def test_counts_stay_counts_of_samples(self) -> None:
        y_true, y_pred, scores = _noisy_predictions()
        weighted: ClassificationMetricValues = ClassificationMetricValues.compute(
            y_true, y_pred, scores, _integer_weights(40)
        )
        unweighted: ClassificationMetricValues = ClassificationMetricValues.compute(
            y_true, y_pred, scores
        )
        self.assertEqual(weighted.num_samples, 40)
        self.assertEqual(weighted.confusion_matrix, unweighted.confusion_matrix)
        self.assertEqual(
            [item.support for item in weighted.per_class],
            [item.support for item in unweighted.per_class],
        )

    def test_zero_weight_samples_are_left_out(self) -> None:
        y_true, y_pred, scores = _noisy_predictions()
        weights: FloatArray = np.ones(40)
        weights[30:] = 0.0
        weighted: ClassificationMetricValues = ClassificationMetricValues.compute(
            y_true, y_pred, scores, weights
        )
        subset: ClassificationMetricValues = ClassificationMetricValues.compute(
            y_true[:30],
            y_pred[:30],
            ClassScores(scores.classes, scores.values[:30], scores.kind),
        )
        self.assertEqual(weighted.num_samples, 30)
        self.assertEqual(weighted.confusion_matrix, subset.confusion_matrix)
        for metric in ClassificationMetric:
            with self.subTest(metric.value):
                self.assertAlmostEqual(_read(metric, weighted), _read(metric, subset))

    def test_misaligned_weights_are_rejected(self) -> None:
        y_true, y_pred, scores = _noisy_predictions()
        with self.assertRaisesRegex(ValueError, "shape"):
            _ = ClassificationMetricValues.compute(y_true, y_pred, scores, np.ones(39))

    def test_invalid_weights_are_rejected(self) -> None:
        y_true, y_pred, scores = _noisy_predictions()
        negative: FloatArray = np.ones(40)
        negative[0] = -1.0
        missing: FloatArray = np.ones(40)
        missing[0] = np.nan
        cases: dict[str, FloatArray] = {
            "non-negative": negative,
            "infinite": missing,
            "positive": np.zeros(40),
        }
        for message, weights in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                _ = ClassificationMetricValues.compute(y_true, y_pred, scores, weights)

    def test_weighted_f1_weights_classes_by_total_weight(self) -> None:
        y_true, y_pred, scores = _noisy_predictions()
        weights: FloatArray = np.ones(y_true.size)
        weights[np.equal(y_true, 0)] = 10.0
        metrics: ClassificationMetricValues = ClassificationMetricValues.compute(
            y_true, y_pred, scores, weights
        )
        totals: FloatArray = np.array(
            [weights[y_true == label].sum() for label in range(3)]
        )
        f1: FloatArray = np.array([item.f1 for item in metrics.per_class])
        self.assertAlmostEqual(
            metrics.weighted_f1, float(np.average(f1, weights=totals))
        )
        with self.assertRaisesRegex(ValueError, "positive"):
            _ = ClassificationMetricValues.compute(y_true, y_pred, scores, np.zeros(40))


class TestProcessor(unittest.TestCase):
    def test_classes_need_positive_weight_to_count(self) -> None:
        X, y, _ = _overlapping_classes()
        weights: FloatArray = np.zeros(y.size)
        weights[y == 0] = 1.0
        processor: ClassificationProcessor = (
            LogisticRegressionParameters().build_processor()
        )
        with self.assertRaisesRegex(ValueError, "at least 2 classes, got 1"):
            processor.fit(X, y, weights)

    def test_integer_weights_match_duplicated_samples(self) -> None:
        X, y, _ = _overlapping_classes()
        weights: NDArray[np.int64] = _integer_weights(y.size)
        weighted: ClassificationProcessor = (
            LogisticRegressionParameters().build_processor()
        )
        weighted.fit(X, y, weights)
        duplicated: ClassificationProcessor = (
            LogisticRegressionParameters().build_processor()
        )
        duplicated.fit(np.repeat(X, weights, axis=0), np.repeat(y, weights))
        np.testing.assert_allclose(
            weighted.compute_outputs(X), duplicated.compute_outputs(X), atol=1e-4
        )

    def test_weights_shift_predictions_toward_heavy_class(self) -> None:
        X, y, weights = _overlapping_classes()
        unweighted: ClassificationProcessor = (
            LogisticRegressionParameters().build_processor()
        )
        unweighted.fit(X, y)
        weighted: ClassificationProcessor = (
            LogisticRegressionParameters().build_processor()
        )
        weighted.fit(X, y, weights)
        self.assertGreater(
            _count_label(weighted.predict(X), 1),
            _count_label(unweighted.predict(X), 1),
        )

    def test_support_matches_what_fit_accepts(self) -> None:
        X, y = separable_blobs()
        weights: FloatArray = np.ones(y.size)
        for parameters in (
            *ALL_PARAMETERS,
            VotingParameters(
                estimators={
                    "logistic": ClassificationMethodConfig(
                        ClassificationMethod.LOGISTIC_REGRESSION
                    ),
                    "forest": ClassificationMethodConfig(
                        ClassificationMethod.RANDOM_FOREST
                    ),
                }
            ),
        ):
            with self.subTest(parameters=type(parameters).__name__):
                processor: ClassificationProcessor = parameters.build_processor()
                if processor.is_sample_weight_supported:
                    processor.fit(X, y, weights)
                else:
                    with self.assertRaisesRegex(ValueError, "sample_weight"):
                        processor.fit(X, y, weights)

    def test_unsupported_methods(self) -> None:
        for parameters in (
            KNearestNeighborsParameters(),
            VotingParameters(
                estimators={
                    "logistic": ClassificationMethodConfig(
                        ClassificationMethod.LOGISTIC_REGRESSION
                    ),
                    "forest": ClassificationMethodConfig(
                        ClassificationMethod.RANDOM_FOREST
                    ),
                }
            ),
        ):
            with self.subTest(parameters=type(parameters).__name__):
                self.assertFalse(
                    parameters.build_processor().is_sample_weight_supported
                )


class TestEvaluator(unittest.TestCase):
    def test_weights_shape_training_and_metrics(self) -> None:
        X, y, weights = _overlapping_classes()
        evaluator: ClassificationEvaluator = ClassificationEvaluator()
        unweighted: EvaluationReport[ClassificationMetricValues] = evaluator.evaluate(
            LogisticRegressionParameters(), X, y
        )
        weighted: EvaluationReport[ClassificationMetricValues] = evaluator.evaluate(
            LogisticRegressionParameters(), X, y, sample_weight=weights
        )
        metric: ClassificationMetric = ClassificationMetric.ACCURACY
        self.assertNotAlmostEqual(
            weighted.model.summarize(metric).mean,
            unweighted.model.summarize(metric).mean,
        )

    def test_training_scope_weights_only_the_fit(self) -> None:
        X, y, weights = _overlapping_classes()
        metric: ClassificationMetric = ClassificationMetric.ACCURACY
        scores: dict[SampleWeightScope | None, float] = {}
        for scope in SampleWeightScope:
            report: EvaluationReport[ClassificationMetricValues] = (
                ClassificationEvaluator(sample_weight_scope=scope).evaluate(
                    LogisticRegressionParameters(), X, y, sample_weight=weights
                )
            )
            scores[scope] = report.model.summarize(metric).mean
        scores[None] = (
            ClassificationEvaluator()
            .evaluate(LogisticRegressionParameters(), X, y)
            .model.summarize(metric)
            .mean
        )
        self.assertEqual(len(set(scores.values())), 3)

    def test_unsupported_candidate_is_rejected_before_training(self) -> None:
        X, y = separable_blobs()
        with self.assertRaisesRegex(ValueError, "'knn' does not support"):
            _ = ClassificationEvaluator().compare(
                {
                    "logistic": LogisticRegressionParameters(),
                    "knn": KNearestNeighborsParameters(),
                },
                X,
                y,
                sample_weight=np.ones(y.size),
            )

    def test_compare_and_importance_accept_weights(self) -> None:
        X, y, weights = _overlapping_classes()
        comparison: ModelComparison[ClassificationMetricValues] = (
            ClassificationEvaluator().compare(
                {
                    "logistic": LogisticRegressionParameters(),
                    "forest": RandomForestParameters(n_estimators=10),
                },
                X,
                y,
                sample_weight=weights,
            )
        )
        self.assertEqual(len(comparison.ranking), 2)
        report: EvaluationReport[ClassificationMetricValues] = (
            ClassificationEvaluator().evaluate(
                LogisticRegressionParameters(),
                X,
                y,
                importance_calculator=PermutationImportanceCalculator(
                    ClassificationMetric.ACCURACY
                ),
                sample_weight=weights,
            )
        )
        self.assertIsNotNone(report.model.feature_importance)


if __name__ == "__main__":
    _ = unittest.main()
