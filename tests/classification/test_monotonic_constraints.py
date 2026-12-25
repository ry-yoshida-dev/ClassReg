from __future__ import annotations

import unittest
from typing import cast

import numpy as np
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from classreg import FeatureScaling
from classreg.classification import (
    ClassificationParameters,
    ClassWeighting,
    DecisionTreeParameters,
    ExtraTreeParameters,
    ExtraTreesParameters,
    HistGradientBoostingParameters,
    LogisticRegressionParameters,
    LogisticRegressionSolver,
    MonotonicConstraint,
    RandomForestParameters,
    SignConstrainedLogisticRegression,
)

INCREASING = MonotonicConstraint.INCREASING
DECREASING = MonotonicConstraint.DECREASING
UNCONSTRAINED = MonotonicConstraint.UNCONSTRAINED


def _rising_data(seed: int = 0) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """The first feature raises the positive class; the second is noise."""
    rng: np.random.Generator = np.random.default_rng(seed)
    features: NDArray[np.float64] = rng.standard_normal((120, 2))
    labels: NDArray[np.int64] = (
        features[:, 0] + 0.3 * rng.standard_normal(120) > 0.8
    ).astype(np.int64)
    return features, labels


def _grid() -> NDArray[np.float64]:
    """Samples along the first feature with the second held at zero."""
    return np.column_stack([np.linspace(-3.0, 3.0, 50), np.zeros(50)])


def _final_estimator(
    parameters: LogisticRegressionParameters,
    sample_weight: NDArray[np.float64] | None = None,
) -> object:
    features, labels = _rising_data()
    processor = parameters.build_processor()
    processor.fit(features, labels, sample_weight)
    assert isinstance(processor.estimator, Pipeline)
    estimator: object = processor.estimator.named_steps["estimator"]
    return estimator


class TestLogisticRegressionConstraints(unittest.TestCase):
    def test_an_inactive_bound_matches_scikit_learn(self) -> None:
        free: object = _final_estimator(
            LogisticRegressionParameters(class_weighting=ClassWeighting.BALANCED)
        )
        # An increasing bound on a rising feature does not bind.
        bounded: object = _final_estimator(
            LogisticRegressionParameters(
                class_weighting=ClassWeighting.BALANCED,
                monotonic_constraints=(INCREASING, UNCONSTRAINED),
            )
        )
        assert isinstance(free, LogisticRegression)
        assert isinstance(bounded, SignConstrainedLogisticRegression)
        np.testing.assert_allclose(bounded.coef_, free.coef_, atol=1e-3)

    def test_a_forbidden_sign_is_held_at_zero(self) -> None:
        estimator: object = _final_estimator(
            LogisticRegressionParameters(
                monotonic_constraints=(DECREASING, UNCONSTRAINED)
            )
        )
        assert isinstance(estimator, SignConstrainedLogisticRegression)
        np.testing.assert_array_equal(estimator.coef_[:, :1], 0.0)

    def test_constrained_model_uses_the_sign_constrained_estimator(self) -> None:
        processor = LogisticRegressionParameters(
            monotonic_constraints=(INCREASING,)
        ).build_processor()
        assert isinstance(processor.estimator, Pipeline)
        estimator: object = processor.estimator.named_steps["estimator"]
        assert isinstance(estimator, SignConstrainedLogisticRegression)
        self.assertEqual(estimator.monotonic_cst, [1])

    def test_unconstrained_entries_keep_scikit_learn(self) -> None:
        processor = LogisticRegressionParameters(
            monotonic_constraints=(UNCONSTRAINED, UNCONSTRAINED)
        ).build_processor()
        assert isinstance(processor.estimator, Pipeline)
        self.assertIsInstance(
            processor.estimator.named_steps["estimator"], LogisticRegression
        )

    def test_constraints_require_lbfgs(self) -> None:
        with self.assertRaisesRegex(ValueError, "lbfgs"):
            _ = LogisticRegressionParameters(
                solver=LogisticRegressionSolver.SAGA,
                monotonic_constraints=(INCREASING,),
            )

    def test_constraints_reject_sample_wise_scaling(self) -> None:
        with self.assertRaisesRegex(ValueError, "scaling"):
            _ = LogisticRegressionParameters(
                scaling=FeatureScaling.UNIT_NORM,
                monotonic_constraints=(INCREASING,),
            )
        _ = LogisticRegressionParameters(
            scaling=FeatureScaling.UNIT_NORM,
            monotonic_constraints=(UNCONSTRAINED,),
        )

    def test_constraints_are_frozen_into_a_tuple(self) -> None:
        parameters = LogisticRegressionParameters(
            monotonic_constraints=cast(
                tuple[MonotonicConstraint, ...], cast(object, [INCREASING])
            )
        )
        self.assertEqual(parameters.monotonic_constraints, (INCREASING,))
        _ = hash(parameters)

    def test_constraints_reject_entries_that_are_not_constraints(self) -> None:
        with self.assertRaises(TypeError):
            _ = DecisionTreeParameters(
                monotonic_constraints=cast(tuple[MonotonicConstraint, ...], (1,))
            )


class TestSignConstrainedLogisticRegression(unittest.TestCase):
    def test_unconstrained_fit_matches_scikit_learn(self) -> None:
        features, labels = _rising_data()
        weights: NDArray[np.float64] = np.linspace(0.5, 2.0, len(labels))
        for is_intercept_fitted in (True, False):
            for class_weighting in ClassWeighting:
                class_weight = class_weighting.to_estimator_argument()
                with self.subTest(
                    fit_intercept=is_intercept_fitted, class_weight=class_weight
                ):
                    expected: object = _final_estimator(
                        LogisticRegressionParameters(
                            C=0.5,
                            is_intercept_fitted=is_intercept_fitted,
                            class_weighting=class_weighting,
                            scaling=FeatureScaling.NONE,
                        ),
                        weights,
                    )
                    assert isinstance(expected, LogisticRegression)
                    actual = SignConstrainedLogisticRegression(
                        C=0.5,
                        fit_intercept=is_intercept_fitted,
                        class_weight=class_weight,
                    ).fit(features, labels, sample_weight=weights)
                    np.testing.assert_allclose(actual.coef_, expected.coef_, atol=1e-3)

    def test_without_intercept_the_intercept_is_zero(self) -> None:
        features, labels = _rising_data()
        estimator = SignConstrainedLogisticRegression(
            monotonic_cst=[1, 0], fit_intercept=False
        ).fit(features, labels)
        np.testing.assert_array_equal(estimator.intercept_, 0.0)

    def test_integer_sample_weights_equal_repeated_rows(self) -> None:
        features, labels = _rising_data()
        weights: NDArray[np.int64] = np.tile(np.array([1, 2, 3]), len(labels) // 3)
        weighted = SignConstrainedLogisticRegression(monotonic_cst=[1, -1]).fit(
            features, labels, sample_weight=weights
        )
        repeated = SignConstrainedLogisticRegression(monotonic_cst=[1, -1]).fit(
            np.repeat(features, weights, axis=0), np.repeat(labels, weights)
        )
        np.testing.assert_allclose(weighted.coef_, repeated.coef_, atol=1e-4)

    def test_string_labels_take_the_later_label_as_positive(self) -> None:
        features, labels = _rising_data()
        names: NDArray[np.str_] = np.array(["no", "yes"])[labels]
        estimator = SignConstrainedLogisticRegression(monotonic_cst=[1, 0]).fit(
            features, names
        )
        self.assertEqual(estimator.classes_.tolist(), ["no", "yes"])
        self.assertTrue(bool((estimator.coef_[:, :1] > 0.0).all()))
        self.assertEqual(
            estimator.predict(np.array([[-3.0, 0.0], [3.0, 0.0]])).tolist(),
            ["no", "yes"],
        )
        probabilities = estimator.predict_proba(_grid())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        self.assertTrue(bool((np.diff(probabilities[:, 1]) >= 0).all()))

    def test_early_stop_warns_about_convergence(self) -> None:
        features, labels = _rising_data()
        with self.assertWarns(ConvergenceWarning):
            _ = SignConstrainedLogisticRegression(max_iter=1).fit(
                100.0 * features, labels
            )

    def test_unfitted_estimator_raises(self) -> None:
        with self.assertRaises(NotFittedError):
            _ = SignConstrainedLogisticRegression().predict(np.zeros((1, 2)))

    def test_clone_keeps_parameters_and_drops_the_fit(self) -> None:
        features, labels = _rising_data()
        estimator = SignConstrainedLogisticRegression(monotonic_cst=[1, 0], C=0.3)
        _ = estimator.fit(features, labels)
        copy = clone(estimator)
        self.assertEqual(copy.get_params(), estimator.get_params())
        with self.assertRaises(NotFittedError):
            _ = copy.coef_

    def test_rejects_more_than_two_classes(self) -> None:
        estimator = SignConstrainedLogisticRegression(monotonic_cst=[1])
        with self.assertRaisesRegex(ValueError, "two classes"):
            _ = estimator.fit(
                np.arange(6.0).reshape(-1, 1), np.array([0, 1, 2, 0, 1, 2])
            )

    def test_rejects_a_constraint_count_other_than_the_features(self) -> None:
        features, labels = _rising_data()
        with self.assertRaisesRegex(ValueError, "entries for 2 features"):
            _ = SignConstrainedLogisticRegression(monotonic_cst=[1]).fit(
                features, labels
            )

    def test_rejects_signs_other_than_minus_one_zero_and_one(self) -> None:
        features, labels = _rising_data()
        with self.assertRaisesRegex(ValueError, "-1, 0 or 1"):
            _ = SignConstrainedLogisticRegression(monotonic_cst=[2, 0]).fit(
                features, labels
            )


class TestTreeConstraints(unittest.TestCase):
    def _constrained_parameters(
        self, constraints: tuple[MonotonicConstraint, ...]
    ) -> list[ClassificationParameters]:
        return [
            DecisionTreeParameters(max_depth=3, monotonic_constraints=constraints),
            ExtraTreeParameters(max_features=None, monotonic_constraints=constraints),
            RandomForestParameters(n_estimators=10, monotonic_constraints=constraints),
            ExtraTreesParameters(n_estimators=10, monotonic_constraints=constraints),
            HistGradientBoostingParameters(
                max_iter=20, min_samples_leaf=5, monotonic_constraints=constraints
            ),
        ]

    def test_scores_follow_the_constraint(self) -> None:
        features, labels = _rising_data()
        for constraint, sign in ((INCREASING, 1.0), (DECREASING, -1.0)):
            for parameters in self._constrained_parameters((constraint, UNCONSTRAINED)):
                with self.subTest(
                    method=type(parameters).__name__, constraint=constraint
                ):
                    processor = parameters.build_processor()
                    processor.fit(features, labels)
                    scores: NDArray[np.floating] = processor.compute_outputs(_grid())[
                        :, 1
                    ]
                    self.assertTrue(bool((sign * np.diff(scores) >= -1e-12).all()))

    def test_multiclass_labels_are_rejected_on_fit(self) -> None:
        features, _ = _rising_data()
        labels: NDArray[np.int64] = np.arange(len(features)) % 3
        processor = DecisionTreeParameters(
            monotonic_constraints=(INCREASING, UNCONSTRAINED)
        ).build_processor()
        with self.assertRaises(ValueError):
            processor.fit(features, labels)
