from __future__ import annotations

import math
import unittest

import numpy as np
from numpy.typing import NDArray

from classreg.tasks.regression import (
    DataSplit,
    EvaluationReport,
    GroupKFoldSplitter,
    HoldoutSplitter,
    KFoldSplitter,
    LeaveOneGroupOutSplitter,
    LeaveOneOutSplitter,
    LeavePGroupsOutSplitter,
    LeavePOutSplitter,
    MetricValues,
    ModelComparison,
    PredefinedSplitter,
    RegressionEvaluator,
    RegressionMetric,
    RepeatedGroupHoldoutSplitter,
    RepeatedHoldoutSplitter,
    RepeatedKFoldSplitter,
    RidgeParameters,
    TimeSeriesSplitter,
)
from tests.tasks.regression.helpers import linear_data


class TestHoldoutSplitter(unittest.TestCase):
    def test_partition_sizes(self) -> None:
        X, y = linear_data(num_samples=100)
        splits: tuple[DataSplit, ...] = HoldoutSplitter(test_fraction=0.25).split(X, y)
        self.assertEqual(len(splits), 1)
        self.assertEqual(splits[0].test_indices.size, 25)
        self.assertEqual(splits[0].train_indices.size, 75)

    def test_invalid_fraction_raises(self) -> None:
        for test_fraction in (0.0, 1.0):
            with self.subTest(test_fraction=test_fraction):
                with self.assertRaises(ValueError):
                    _ = HoldoutSplitter(test_fraction=test_fraction)


class TestKFoldSplitter(unittest.TestCase):
    def test_test_partitions_cover_all_samples_once(self) -> None:
        X, y = linear_data()
        splits: tuple[DataSplit, ...] = KFoldSplitter(n_splits=3).split(X, y)
        test_indices: NDArray[np.intp] = np.concatenate(
            [split.test_indices for split in splits]
        )
        self.assertEqual(np.sort(test_indices).tolist(), list(range(y.size)))
        for split in splits:
            self.assertEqual(
                np.intersect1d(split.train_indices, split.test_indices).size, 0
            )

    def test_is_reproducible(self) -> None:
        X, y = linear_data()
        first: tuple[DataSplit, ...] = KFoldSplitter(random_state=1).split(X, y)
        second: tuple[DataSplit, ...] = KFoldSplitter(random_state=1).split(X, y)
        np.testing.assert_array_equal(first[0].test_indices, second[0].test_indices)

    def test_unshuffled_ignores_random_state(self) -> None:
        X, y = linear_data()
        splits: tuple[DataSplit, ...] = KFoldSplitter(
            is_shuffled=False, random_state=1
        ).split(X, y)
        self.assertEqual(len(splits), 5)

    def test_invalid_n_splits_raises(self) -> None:
        with self.assertRaises(ValueError):
            _ = KFoldSplitter(n_splits=1)


class TestGroupKFoldSplitter(unittest.TestCase):
    def test_groups_never_cross_partitions(self) -> None:
        X, y = linear_data()
        groups: NDArray[np.int64] = np.arange(y.size) % 12
        splits: tuple[DataSplit, ...] = GroupKFoldSplitter(n_splits=3).split(
            X, y, groups
        )
        for split in splits:
            self.assertEqual(
                np.intersect1d(
                    groups[split.train_indices], groups[split.test_indices]
                ).size,
                0,
            )

    def test_group_length_mismatch_raises(self) -> None:
        X, y = linear_data()
        splitter: GroupKFoldSplitter = GroupKFoldSplitter()
        with self.assertRaises(ValueError):
            _ = splitter.split(X, y, np.array([0, 1]))

    def test_missing_groups_raise(self) -> None:
        X, y = linear_data()
        with self.assertRaisesRegex(ValueError, "groups"):
            _ = RegressionEvaluator(splitter=GroupKFoldSplitter()).evaluate(
                RidgeParameters(), X, y
            )


class TestTimeSeriesSplitter(unittest.TestCase):
    def test_training_precedes_test_with_gap(self) -> None:
        X, y = linear_data()
        splits: tuple[DataSplit, ...] = TimeSeriesSplitter(n_splits=3, gap=2).split(
            X, y
        )
        for split in splits:
            self.assertEqual(
                int(split.train_indices.max()) + 3, int(split.test_indices.min())
            )

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            _ = TimeSeriesSplitter(n_splits=1)
        with self.assertRaises(ValueError):
            _ = TimeSeriesSplitter(gap=-1)
        with self.assertRaises(ValueError):
            _ = TimeSeriesSplitter(test_size=0)


class TestRepeatedKFoldSplitter(unittest.TestCase):
    def test_each_repeat_covers_all_samples_once(self) -> None:
        X, y = linear_data()
        splits: tuple[DataSplit, ...] = RepeatedKFoldSplitter(
            n_splits=3, n_repeats=2
        ).split(X, y)
        self.assertEqual(len(splits), 6)
        for repeat in (splits[:3], splits[3:]):
            test_indices: NDArray[np.intp] = np.concatenate(
                [split.test_indices for split in repeat]
            )
            self.assertEqual(np.sort(test_indices).tolist(), list(range(y.size)))

    def test_repeats_differ_and_are_reproducible(self) -> None:
        X, y = linear_data()
        first: tuple[DataSplit, ...] = RepeatedKFoldSplitter(
            n_splits=3, n_repeats=2, random_state=1
        ).split(X, y)
        second: tuple[DataSplit, ...] = RepeatedKFoldSplitter(
            n_splits=3, n_repeats=2, random_state=1
        ).split(X, y)
        np.testing.assert_array_equal(first[0].test_indices, second[0].test_indices)
        self.assertFalse(np.array_equal(first[0].test_indices, first[3].test_indices))

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            _ = RepeatedKFoldSplitter(n_splits=1)
        with self.assertRaises(ValueError):
            _ = RepeatedKFoldSplitter(n_repeats=0)
        with self.assertRaises(TypeError):
            _ = RepeatedKFoldSplitter(n_repeats=True)

    def test_evaluator_reports_every_fold(self) -> None:
        X, y = linear_data()
        report: EvaluationReport[MetricValues] = RegressionEvaluator(
            splitter=RepeatedKFoldSplitter(n_splits=3, n_repeats=2)
        ).evaluate(RidgeParameters(), X, y)
        self.assertEqual(len(report.model.folds), 6)


class TestRepeatedHoldoutSplitter(unittest.TestCase):
    def test_partition_sizes(self) -> None:
        X, y = linear_data(num_samples=100)
        splits: tuple[DataSplit, ...] = RepeatedHoldoutSplitter(
            n_repeats=3, test_fraction=0.25
        ).split(X, y)
        self.assertEqual(len(splits), 3)
        for split in splits:
            self.assertEqual(split.test_indices.size, 25)
            self.assertEqual(split.train_indices.size, 75)
            self.assertEqual(
                np.intersect1d(split.train_indices, split.test_indices).size, 0
            )
        self.assertFalse(np.array_equal(splits[0].test_indices, splits[1].test_indices))

    def test_invalid_arguments_raise(self) -> None:
        for test_fraction in (0.0, 1.0, math.nan):
            with self.subTest(test_fraction=test_fraction):
                with self.assertRaises(ValueError):
                    _ = RepeatedHoldoutSplitter(test_fraction=test_fraction)
        with self.assertRaises(ValueError):
            _ = RepeatedHoldoutSplitter(n_repeats=0)
        with self.assertRaises(TypeError):
            _ = RepeatedHoldoutSplitter(n_repeats=True)


class TestLeaveOneGroupOutSplitter(unittest.TestCase):
    def test_tests_on_each_group_once(self) -> None:
        X, y = linear_data(num_samples=30)
        groups: NDArray[np.int64] = np.arange(30) % 5
        splits: tuple[DataSplit, ...] = LeaveOneGroupOutSplitter().split(X, y, groups)
        self.assertEqual(len(splits), 5)
        for split in splits:
            self.assertEqual(np.unique(groups[split.test_indices]).size, 1)
            self.assertEqual(
                np.intersect1d(
                    groups[split.train_indices], groups[split.test_indices]
                ).size,
                0,
            )
        tested: NDArray[np.intp] = np.concatenate(
            [split.test_indices for split in splits]
        )
        self.assertEqual(np.sort(tested).tolist(), list(range(30)))

    def test_invalid_groups_raise(self) -> None:
        X, y = linear_data(num_samples=4)
        with self.assertRaises(TypeError):
            _ = LeaveOneGroupOutSplitter().split(X, y, np.array([0.5, 1.5, 0.5, 1.5]))
        with self.assertRaises(ValueError):
            _ = LeaveOneGroupOutSplitter().split(X, y, np.array([0, 1]))
        with self.assertRaises(ValueError):
            _ = LeaveOneGroupOutSplitter().split(X, y, np.zeros(4, dtype=np.int64))

    def test_evaluator_reports_every_group(self) -> None:
        X, y = linear_data(num_samples=30)
        report: EvaluationReport[MetricValues] = RegressionEvaluator(
            splitter=LeaveOneGroupOutSplitter()
        ).evaluate(RidgeParameters(), X, y, groups=np.arange(30) % 5)
        self.assertEqual(len(report.model.folds), 5)


class TestLeavePGroupsOutSplitter(unittest.TestCase):
    def test_tests_on_every_combination(self) -> None:
        X, y = linear_data(num_samples=30)
        groups: NDArray[np.int64] = np.arange(30) % 5
        splits: tuple[DataSplit, ...] = LeavePGroupsOutSplitter(n_groups=2).split(
            X, y, groups
        )
        self.assertEqual(len(splits), math.comb(5, 2))
        for split in splits:
            self.assertEqual(np.unique(groups[split.test_indices]).size, 2)
            self.assertEqual(
                np.intersect1d(
                    groups[split.train_indices], groups[split.test_indices]
                ).size,
                0,
            )

    def test_too_many_folds_raise_before_any_fold_is_built(self) -> None:
        X: NDArray[np.float64] = np.zeros((20000, 1))
        y: NDArray[np.float64] = np.zeros(20000)
        splitter: LeavePGroupsOutSplitter = LeavePGroupsOutSplitter(n_groups=10000)
        with self.assertRaisesRegex(ValueError, "max_splits"):
            _ = splitter.split(X, y, np.arange(20000))

    def test_invalid_arguments_raise(self) -> None:
        X, y = linear_data(num_samples=4)
        groups: NDArray[np.int64] = np.array([0, 0, 1, 1])
        with self.assertRaises(ValueError):
            _ = LeavePGroupsOutSplitter(n_groups=0)
        with self.assertRaises(ValueError):
            _ = LeavePGroupsOutSplitter(max_splits=0)
        with self.assertRaises(TypeError):
            _ = LeavePGroupsOutSplitter(n_groups=True)
        with self.assertRaises(ValueError):
            _ = LeavePGroupsOutSplitter(n_groups=2).split(X, y, groups)


class TestLeavePOutSplitter(unittest.TestCase):
    def test_tests_on_every_combination(self) -> None:
        X, y = linear_data(num_samples=6)
        splits: tuple[DataSplit, ...] = LeavePOutSplitter(p=2).split(X, y)
        self.assertEqual(len(splits), math.comb(6, 2))
        combinations: set[bytes] = set()
        for split in splits:
            self.assertEqual(split.test_indices.size, 2)
            self.assertEqual(split.train_indices.size, 4)
            combinations.add(split.test_indices.tobytes())
        self.assertEqual(len(combinations), math.comb(6, 2))

    def test_too_many_folds_raise_before_any_fold_is_built(self) -> None:
        X: NDArray[np.float64] = np.zeros((20000, 1))
        y: NDArray[np.float64] = np.zeros(20000)
        with self.assertRaisesRegex(ValueError, "max_splits"):
            _ = LeavePOutSplitter(p=10000).split(X, y)
        self.assertEqual(
            len(LeavePOutSplitter(p=1, max_splits=1000).split(X[:1000], y[:1000])), 1000
        )

    def test_invalid_arguments_raise(self) -> None:
        X, y = linear_data(num_samples=4)
        with self.assertRaises(ValueError):
            _ = LeavePOutSplitter(p=0)
        with self.assertRaises(ValueError):
            _ = LeavePOutSplitter(max_splits=0)
        with self.assertRaises(TypeError):
            _ = LeavePOutSplitter(p=True)
        with self.assertRaises(ValueError):
            _ = LeavePOutSplitter(p=4).split(X, y)

    def test_r2_is_defined_with_two_test_samples(self) -> None:
        X, y = linear_data(num_samples=12)
        report: EvaluationReport[MetricValues] = RegressionEvaluator(
            splitter=LeavePOutSplitter(p=2)
        ).evaluate(RidgeParameters(), X, y)
        self.assertEqual(len(report.model.folds), math.comb(12, 2))
        self.assertIsNotNone(report.model.folds[0].test_metrics.r2)


class TestPredefinedSplitter(unittest.TestCase):
    def test_uses_the_given_folds(self) -> None:
        X, y = linear_data(num_samples=6)
        splits: tuple[DataSplit, ...] = PredefinedSplitter(training_group=-1).split(
            X, y, np.array([-1, -1, 0, 0, 1, 1])
        )
        self.assertEqual(
            [split.test_indices.tolist() for split in splits], [[2, 3], [4, 5]]
        )
        self.assertEqual(splits[0].train_indices.tolist(), [0, 1, 4, 5])

    def test_single_validation_set(self) -> None:
        X, y = linear_data(num_samples=4)
        splits: tuple[DataSplit, ...] = PredefinedSplitter(training_group=-1).split(
            X, y, np.array([-1, -1, -1, 0])
        )
        self.assertEqual(len(splits), 1)
        self.assertEqual(splits[0].test_indices.tolist(), [3])

    def test_invalid_folds_raise(self) -> None:
        X, y = linear_data(num_samples=3)
        splitter: PredefinedSplitter = PredefinedSplitter(training_group=-1)
        with self.assertRaises(TypeError):
            _ = splitter.split(X, y, np.array([0.5, -1.0, 0.5]))
        invalid: tuple[list[int], ...] = ([-1, -1, -1], [0, 0, 0])
        for folds in invalid:
            with self.subTest(folds=folds):
                with self.assertRaises(ValueError):
                    _ = splitter.split(X, y, np.array(folds))
        with self.assertRaises(ValueError):
            _ = splitter.split(X, y, np.array([-1, 0]))


class TestRepeatedGroupHoldoutSplitter(unittest.TestCase):
    def test_groups_never_cross_partitions(self) -> None:
        X, y = linear_data(num_samples=40)
        groups: NDArray[np.int64] = np.arange(40) % 10
        splits: tuple[DataSplit, ...] = RepeatedGroupHoldoutSplitter(
            n_repeats=4, test_fraction=0.2
        ).split(X, y, groups)
        self.assertEqual(len(splits), 4)
        for split in splits:
            self.assertEqual(np.unique(groups[split.test_indices]).size, 2)
            self.assertEqual(
                np.intersect1d(
                    groups[split.train_indices], groups[split.test_indices]
                ).size,
                0,
            )
        self.assertFalse(np.array_equal(splits[0].test_indices, splits[1].test_indices))

    def test_is_reproducible(self) -> None:
        X, y = linear_data(num_samples=40)
        splitter: RepeatedGroupHoldoutSplitter = RepeatedGroupHoldoutSplitter()
        groups: NDArray[np.int64] = np.arange(40) % 10
        self.assertTrue(
            np.array_equal(
                splitter.split(X, y, groups)[0].test_indices,
                splitter.split(X, y, groups)[0].test_indices,
            )
        )

    def test_invalid_arguments_raise(self) -> None:
        X, y = linear_data(num_samples=4)
        for test_fraction in (0.0, 1.0, math.nan):
            with self.subTest(test_fraction=test_fraction):
                with self.assertRaises(ValueError):
                    _ = RepeatedGroupHoldoutSplitter(test_fraction=test_fraction)
        with self.assertRaises(ValueError):
            _ = RepeatedGroupHoldoutSplitter(n_repeats=0)
        with self.assertRaises(TypeError):
            _ = RepeatedGroupHoldoutSplitter().split(
                X, y, np.array([0.5, 0.5, 1.5, 1.5])
            )
        with self.assertRaises(ValueError):
            _ = RepeatedGroupHoldoutSplitter().split(X, y, np.array([0, 1]))
        with self.assertRaises(ValueError):
            _ = RepeatedGroupHoldoutSplitter().split(X, y, np.zeros(4, dtype=np.int64))


class TestLeaveOneOutSplitter(unittest.TestCase):
    def test_each_sample_is_tested_once(self) -> None:
        X, y = linear_data(num_samples=10)
        splits: tuple[DataSplit, ...] = LeaveOneOutSplitter().split(X, y)
        self.assertEqual(
            sorted(split.test_indices.item() for split in splits), list(range(10))
        )
        for split in splits:
            self.assertEqual(split.train_indices.size, 9)

    def test_single_sample_raises(self) -> None:
        X, y = linear_data(num_samples=1)
        with self.assertRaises(ValueError):
            _ = LeaveOneOutSplitter().split(X, y)

    def test_evaluation_renders_with_undefined_metrics(self) -> None:
        X, y = linear_data(num_samples=20)
        report: EvaluationReport[MetricValues] = RegressionEvaluator(
            splitter=LeaveOneOutSplitter()
        ).evaluate(RidgeParameters(), X, y)
        self.assertEqual(len(report.model.folds), 20)
        self.assertIsNone(report.model.folds[0].test_metrics.r2)
        self.assertIn("rmse", report.format_table())

    def test_comparison_ranks_by_defined_metric(self) -> None:
        X, y = linear_data(num_samples=20)
        comparison: ModelComparison[MetricValues] = RegressionEvaluator(
            splitter=LeaveOneOutSplitter()
        ).compare({"ridge": RidgeParameters()}, X, y, RegressionMetric.RMSE)
        self.assertEqual(comparison.best.name, "ridge")


if __name__ == "__main__":
    _ = unittest.main()
