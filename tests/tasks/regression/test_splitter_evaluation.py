from __future__ import annotations

import math
import unittest

import numpy as np

from classreg.tasks.regression import (
    EvaluationReport,
    ModelComparison,
    RegressionEvaluator,
    RegressionMetric,
    RegressionMetricValues,
    RidgeParameters,
    SplitterConfig,
    SplitterMethod,
)
from tests.tasks.regression.helpers import linear_data


class TestRepeatedSplits(unittest.TestCase):
    def test_evaluator_reports_every_fold(self) -> None:
        X, y = linear_data()
        report: EvaluationReport[RegressionMetricValues] = RegressionEvaluator(
            splitter=SplitterConfig(
                SplitterMethod.REPEATED_K_FOLD, {"n_splits": 3, "n_repeats": 2}
            )
        ).evaluate(RidgeParameters(), X, y)
        self.assertEqual(len(report.model.folds), 6)


class TestGroupSplits(unittest.TestCase):
    def test_evaluator_reports_every_group(self) -> None:
        X, y = linear_data(num_samples=30)
        report: EvaluationReport[RegressionMetricValues] = RegressionEvaluator(
            splitter=SplitterConfig(SplitterMethod.LEAVE_ONE_GROUP_OUT)
        ).evaluate(RidgeParameters(), X, y, groups=np.arange(30) % 5)
        self.assertEqual(len(report.model.folds), 5)

    def test_comparison_keeps_groups_together(self) -> None:
        X, y = linear_data(num_samples=30)
        comparison: ModelComparison[RegressionMetricValues] = RegressionEvaluator(
            splitter=SplitterConfig(SplitterMethod.GROUP_K_FOLD, {"n_splits": 3})
        ).compare({"ridge": RidgeParameters()}, X, y, groups=np.arange(30) % 6)
        self.assertEqual(len(comparison.best.evaluation.folds), 3)

    def test_missing_groups_raise(self) -> None:
        X, y = linear_data(num_samples=30)
        evaluator: RegressionEvaluator = RegressionEvaluator(
            splitter=SplitterConfig(SplitterMethod.GROUP_K_FOLD)
        )
        with self.assertRaises(ValueError):
            _ = evaluator.evaluate(RidgeParameters(), X, y)

    def test_predefined_training_group_always_trains(self) -> None:
        X, y = linear_data(num_samples=30)
        groups = np.repeat(np.array(["train", "validation"]), [20, 10])
        report: EvaluationReport[RegressionMetricValues] = RegressionEvaluator(
            splitter=SplitterConfig(
                SplitterMethod.PREDEFINED, {"training_group": "train"}
            )
        ).evaluate(RidgeParameters(), X, y, groups=groups)
        self.assertEqual(len(report.model.folds), 1)
        self.assertEqual(report.model.folds[0].test_metrics.num_samples, 10)


class TestLeavePOutSplits(unittest.TestCase):
    def test_r2_is_defined_with_two_test_samples(self) -> None:
        X, y = linear_data(num_samples=12)
        report: EvaluationReport[RegressionMetricValues] = RegressionEvaluator(
            splitter=SplitterConfig(SplitterMethod.LEAVE_P_OUT, {"p": 2})
        ).evaluate(RidgeParameters(), X, y)
        self.assertEqual(len(report.model.folds), math.comb(12, 2))
        self.assertIsNotNone(report.model.folds[0].test_metrics.r2)


class TestLeaveOneOutSplits(unittest.TestCase):
    def test_evaluation_renders_with_undefined_metrics(self) -> None:
        X, y = linear_data(num_samples=20)
        report: EvaluationReport[RegressionMetricValues] = RegressionEvaluator(
            splitter=SplitterConfig(SplitterMethod.LEAVE_ONE_OUT)
        ).evaluate(RidgeParameters(), X, y)
        self.assertEqual(len(report.model.folds), 20)
        self.assertIsNone(report.model.folds[0].test_metrics.r2)
        self.assertIn("rmse", report.format_table())

    def test_comparison_ranks_by_defined_metric(self) -> None:
        X, y = linear_data(num_samples=20)
        comparison: ModelComparison[RegressionMetricValues] = RegressionEvaluator(
            splitter=SplitterConfig(SplitterMethod.LEAVE_ONE_OUT)
        ).compare({"ridge": RidgeParameters()}, X, y, RegressionMetric.RMSE)
        self.assertEqual(comparison.best.name, "ridge")


if __name__ == "__main__":
    _ = unittest.main()
