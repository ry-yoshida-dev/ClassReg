from __future__ import annotations

import unittest

import numpy as np
from array_type import NumericArray
from numpy.typing import NDArray

from classreg.tasks.classification import (
    ClassificationEvaluator,
    ClassificationMetric,
    ClassificationMetricValues,
    EvaluationReport,
    FeatureImportance,
    LinearSVCParameters,
    LogisticRegressionParameters,
    PermutationImportanceCalculator,
)
from classreg.tasks.classification.types import GroupArray
from tests.tasks.classification.helpers import (
    PREDEFINED_FOLDS,
    TRAINING_GROUP,
    single_class_test_folds,
)


def _one_informative_feature() -> tuple[NumericArray, NDArray[np.int64]]:
    rng: np.random.Generator = np.random.default_rng(0)
    features: NumericArray = rng.standard_normal((120, 3))
    labels: NDArray[np.int64] = (features[:, 1] > 0).astype(np.int64)
    return features, labels


class TestClassificationPermutationImportance(unittest.TestCase):
    def test_finds_the_informative_feature(self) -> None:
        X, y = _one_informative_feature()
        report: EvaluationReport[ClassificationMetricValues] = (
            ClassificationEvaluator().evaluate(
                LogisticRegressionParameters(),
                X,
                y,
                importance_calculator=PermutationImportanceCalculator(
                    ClassificationMetric.ROC_AUC
                ),
            )
        )
        importance: FeatureImportance = report.get_feature_importance()
        self.assertEqual(importance.get_ranking()[0], "x1")
        self.assertGreater(importance.get_mean("x1"), 0.3)

    def test_rejects_metric_undefined_for_score_kind_before_training(self) -> None:
        X, y = _one_informative_feature()
        with self.assertRaisesRegex(ValueError, "LinearSVC"):
            _ = ClassificationEvaluator().evaluate(
                LinearSVCParameters(),
                X,
                y,
                importance_calculator=PermutationImportanceCalculator(
                    ClassificationMetric.LOG_LOSS
                ),
            )

    def test_skips_folds_where_metric_is_undefined(self) -> None:
        X, y, test_folds = single_class_test_folds()
        evaluator: ClassificationEvaluator = ClassificationEvaluator(
            splitter=PREDEFINED_FOLDS, is_baseline_evaluated=False
        )
        report: EvaluationReport[ClassificationMetricValues] = evaluator.evaluate(
            LogisticRegressionParameters(),
            X,
            y,
            importance_calculator=PermutationImportanceCalculator(
                ClassificationMetric.ROC_AUC, n_repeats=3
            ),
            groups=test_folds,
        )
        self.assertIsNone(report.model.folds[0].feature_importance)
        self.assertEqual(report.get_feature_importance().num_observations, 3)

    def test_metric_undefined_in_every_fold_leaves_importance_out(self) -> None:
        X, y, test_folds = single_class_test_folds()
        only_first: GroupArray = test_folds.copy()
        only_first[only_first == 1] = TRAINING_GROUP
        evaluator: ClassificationEvaluator = ClassificationEvaluator(
            splitter=PREDEFINED_FOLDS, is_baseline_evaluated=False
        )
        report: EvaluationReport[ClassificationMetricValues] = evaluator.evaluate(
            LogisticRegressionParameters(),
            X,
            y,
            importance_calculator=PermutationImportanceCalculator(
                ClassificationMetric.ROC_AUC
            ),
            groups=only_first,
        )
        self.assertIsNone(report.model.feature_importance)
        self.assertTrue(report.model.is_defined(ClassificationMetric.ACCURACY))


if __name__ == "__main__":
    _ = unittest.main()
