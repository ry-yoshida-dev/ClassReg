from __future__ import annotations

import unittest

import numpy as np
from numpy.typing import NDArray

from classreg.tasks.regression import (
    DecisionTreeParameters,
    ExtraTreeParameters,
    ExtraTreesParameters,
    HistGradientBoostingParameters,
    MonotonicFeatures,
    RandomForestParameters,
    RegressionMethod,
    RegressionMethodConfig,
    RegressionParameters,
)

from .helpers import linear_data

FIRST_INCREASING = MonotonicFeatures(increasing=(0,))
FIRST_DECREASING = MonotonicFeatures(decreasing=(0,))


def _grid() -> NDArray[np.float64]:
    """Samples along the first feature with the others held at zero."""
    return np.column_stack([np.linspace(-3.0, 3.0, 50), np.zeros((50, 2))])


def _constrained_parameters(
    features: MonotonicFeatures,
) -> list[RegressionParameters]:
    return [
        DecisionTreeParameters(max_depth=3, monotonic_features=features),
        ExtraTreeParameters(monotonic_features=features),
        RandomForestParameters(n_estimators=10, monotonic_features=features),
        ExtraTreesParameters(n_estimators=10, monotonic_features=features),
        HistGradientBoostingParameters(
            max_iter=20, min_samples_leaf=5, monotonic_features=features
        ),
    ]


class TestRegressionTreeConstraints(unittest.TestCase):
    def test_predictions_follow_the_constraint(self) -> None:
        # The first feature raises the target, so both directions are tested
        # with and against the data.
        features, targets = linear_data()
        for constraint, sign in ((FIRST_INCREASING, 1.0), (FIRST_DECREASING, -1.0)):
            for parameters in _constrained_parameters(constraint):
                with self.subTest(
                    method=type(parameters).__name__, constraint=constraint
                ):
                    processor = parameters.build_processor()
                    processor.fit(features, targets)
                    predictions: NDArray[np.floating] = processor.predict(_grid())
                    self.assertTrue(bool((sign * np.diff(predictions) >= -1e-12).all()))

    def test_constraints_reach_a_tree_inside_bagging(self) -> None:
        features, targets = linear_data()
        processor = RegressionMethodConfig(
            RegressionMethod.BAGGING,
            {
                "estimator": {
                    "method": "DecisionTree",
                    "parameters": {"monotonic_features": {"decreasing": [0]}},
                },
                "n_estimators": 3,
            },
        ).build_processor()
        processor.fit(features, targets)
        predictions: NDArray[np.floating] = processor.predict(_grid())
        self.assertTrue(bool((np.diff(predictions) <= 1e-12).all()))

    def test_refitting_expands_constraints_for_the_new_feature_count(self) -> None:
        features, targets = linear_data()
        processor = DecisionTreeParameters(
            max_depth=3, monotonic_features=FIRST_INCREASING
        ).build_processor()
        processor.fit(features, targets)
        processor.fit(features[:, :2], targets)
        self.assertEqual(processor.predict(features[:5, :2]).shape, (5,))
