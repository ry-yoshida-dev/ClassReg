from __future__ import annotations

import unittest

from classreg import MonotonicConstraint

INCREASING = MonotonicConstraint.INCREASING
DECREASING = MonotonicConstraint.DECREASING
UNCONSTRAINED = MonotonicConstraint.UNCONSTRAINED


class TestMonotonicConstraint(unittest.TestCase):
    def test_arguments_are_none_without_a_constrained_feature(self) -> None:
        self.assertIsNone(MonotonicConstraint.to_estimator_arguments(()))
        self.assertIsNone(
            MonotonicConstraint.to_estimator_arguments((UNCONSTRAINED, UNCONSTRAINED))
        )

    def test_arguments_follow_column_order(self) -> None:
        self.assertEqual(
            MonotonicConstraint.to_estimator_arguments(
                (INCREASING, UNCONSTRAINED, DECREASING)
            ),
            [1, 0, -1],
        )

    def test_any_constrained(self) -> None:
        self.assertFalse(MonotonicConstraint.is_any_constrained(()))
        self.assertFalse(MonotonicConstraint.is_any_constrained((UNCONSTRAINED,)))
        self.assertTrue(
            MonotonicConstraint.is_any_constrained((UNCONSTRAINED, DECREASING))
        )

    def test_freeze_returns_a_tuple(self) -> None:
        self.assertEqual(
            MonotonicConstraint.freeze([INCREASING, DECREASING]),
            (INCREASING, DECREASING),
        )

    def test_freeze_rejects_entries_that_are_not_constraints(self) -> None:
        with self.assertRaises(TypeError):
            _ = MonotonicConstraint.freeze([INCREASING, 1])
