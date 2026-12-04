from __future__ import annotations

import unittest
from typing import cast

import numpy as np
from numpy.typing import NDArray

from classreg.regression import (
    DecisionTreeParameters,
    ExtraTreeParameters,
    ExtraTreesParameters,
    HistGradientBoostingParameters,
    MonotonicConstraint,
    RandomForestParameters,
    RegressionParameters,
)

from .helpers import linear_data

INCREASING = MonotonicConstraint.INCREASING
DECREASING = MonotonicConstraint.DECREASING
UNCONSTRAINED = MonotonicConstraint.UNCONSTRAINED


def _grid() -> NDArray[np.float64]:
    """Samples along the first feature with the others held at zero."""
    return np.column_stack([np.linspace(-3.0, 3.0, 50), np.zeros((50, 2))])


def _constrained_parameters(
    constraints: tuple[MonotonicConstraint, ...],
) -> list[RegressionParameters]:
    return [
        DecisionTreeParameters(max_depth=3, monotonic_constraints=constraints),
        ExtraTreeParameters(monotonic_constraints=constraints),
        RandomForestParameters(n_estimators=10, monotonic_constraints=constraints),
        ExtraTreesParameters(n_estimators=10, monotonic_constraints=constraints),
        HistGradientBoostingParameters(
            max_iter=20, min_samples_leaf=5, monotonic_constraints=constraints
        ),
    ]


class TestRegressionTreeConstraints(unittest.TestCase):
    def test_predictions_follow_the_constraint(self) -> None:
        # The first feature raises the target, so both directions are tested
        # with and against the data.
        features, targets = linear_data()
        for constraint, sign in ((INCREASING, 1.0), (DECREASING, -1.0)):
            for parameters in _constrained_parameters(
                (constraint, UNCONSTRAINED, UNCONSTRAINED)
            ):
                with self.subTest(
                    method=type(parameters).__name__, constraint=constraint
                ):
                    processor = parameters.build_processor()
                    processor.fit(features, targets)
                    predictions: NDArray[np.floating] = processor.predict(_grid())
                    self.assertTrue(bool((sign * np.diff(predictions) >= -1e-12).all()))

    def test_constraints_are_frozen_into_a_tuple(self) -> None:
        parameters = DecisionTreeParameters(
            monotonic_constraints=cast(
                tuple[MonotonicConstraint, ...], cast(object, [INCREASING])
            )
        )
        self.assertEqual(parameters.monotonic_constraints, (INCREASING,))

    def test_constraints_reject_entries_that_are_not_constraints(self) -> None:
        with self.assertRaises(TypeError):
            _ = HistGradientBoostingParameters(
                monotonic_constraints=cast(tuple[MonotonicConstraint, ...], ("up",))
            )
