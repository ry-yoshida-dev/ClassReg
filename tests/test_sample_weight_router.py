from __future__ import annotations

import unittest

import numpy as np
from numpy.typing import NDArray
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from classreg.sample_weight_router import SampleWeightRouter
from classreg.types import FloatArray


def _data() -> tuple[FloatArray, NDArray[np.float64], FloatArray]:
    rng: np.random.Generator = np.random.default_rng(0)
    features: FloatArray = rng.standard_normal((40, 2))
    targets: NDArray[np.float64] = features @ np.array([1.0, -2.0]) + rng.normal(
        scale=0.5, size=40
    )
    weights: FloatArray = rng.uniform(0.1, 3.0, size=40)
    return features, targets, weights


def _weighted_least_squares(
    X: FloatArray, y: NDArray[np.float64], weights: FloatArray | None
) -> FloatArray:
    """Return the fitted values of least squares with an intercept."""
    design: FloatArray = np.column_stack([np.ones(len(X)), X])
    root: FloatArray = np.sqrt(np.ones(len(X)) if weights is None else weights)
    solution: FloatArray = np.linalg.lstsq(
        design * root[:, np.newaxis], y * root, rcond=None
    )[0]
    return design @ solution


def _linear_pipeline(scaler: object) -> Pipeline[np.floating]:
    return Pipeline([("scaler", scaler), ("model", LinearRegression())])


class TestIsSupported(unittest.TestCase):
    def test_reads_fit_signature(self) -> None:
        self.assertTrue(SampleWeightRouter.is_supported(LinearRegression()))
        self.assertFalse(SampleWeightRouter.is_supported(KNeighborsRegressor()))

    def test_judges_pipeline_by_final_step(self) -> None:
        self.assertTrue(
            SampleWeightRouter.is_supported(_linear_pipeline(MinMaxScaler()))
        )
        unsupported: Pipeline[np.floating] = Pipeline(
            [("scaler", StandardScaler()), ("model", KNeighborsRegressor())]
        )
        self.assertFalse(SampleWeightRouter.is_supported(unsupported))

    def test_judges_target_transformation_by_inner_regressor(self) -> None:
        self.assertTrue(
            SampleWeightRouter.is_supported(
                TransformedTargetRegressor(regressor=LinearRegression())
            )
        )
        self.assertFalse(
            SampleWeightRouter.is_supported(
                TransformedTargetRegressor(regressor=KNeighborsRegressor())
            )
        )


class TestFit(unittest.TestCase):
    def test_weights_reach_every_accepting_step_of_pipeline(self) -> None:
        X, y, weights = _data()
        scaler: StandardScaler = StandardScaler()
        pipeline: Pipeline[np.floating] = _linear_pipeline(scaler)
        SampleWeightRouter.fit(pipeline, X, y, weights)
        np.testing.assert_allclose(
            scaler.mean_,
            np.average(X, axis=0, weights=weights),
        )
        np.testing.assert_allclose(
            pipeline.predict(X), _weighted_least_squares(X, y, weights)
        )

    def test_steps_without_weights_are_fitted_unweighted(self) -> None:
        X, y, weights = _data()
        scaler: MinMaxScaler = MinMaxScaler()
        pipeline: Pipeline[np.floating] = _linear_pipeline(scaler)
        SampleWeightRouter.fit(pipeline, X, y, weights)
        np.testing.assert_allclose(
            scaler.data_min_,
            X.min(axis=0),
        )
        np.testing.assert_allclose(
            pipeline.predict(X), _weighted_least_squares(X, y, weights)
        )

    def test_without_weights_fits_unweighted(self) -> None:
        X, y, _ = _data()
        pipeline: Pipeline[np.floating] = _linear_pipeline(StandardScaler())
        SampleWeightRouter.fit(pipeline, X, y, None)
        np.testing.assert_allclose(
            pipeline.predict(X), _weighted_least_squares(X, y, None)
        )

    def test_unsupported_estimator_is_rejected(self) -> None:
        X, y, weights = _data()
        with self.assertRaisesRegex(ValueError, "KNeighborsRegressor"):
            SampleWeightRouter.fit(KNeighborsRegressor(), X, y, weights)

    def test_all_zero_weights_are_rejected(self) -> None:
        X, y, _ = _data()
        with self.assertRaisesRegex(ValueError, "positive"):
            SampleWeightRouter.fit(LinearRegression(), X, y, np.zeros(len(y)))


if __name__ == "__main__":
    _ = unittest.main()
