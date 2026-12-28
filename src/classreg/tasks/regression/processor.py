from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import numpy as np
from array_type import FloatArray, NumericArray
from sklearn.exceptions import NotFittedError

from ...hyperparameters.monotonicity import MonotonicFeaturesBinder
from ...sample_weight.router import SampleWeightRouter
from .dataset import RegressionDataset
from .method import RegressionMethod
from .metrics import RegressionMetricValues
from .protocol import RegressorLike
from .types import TargetArray, WeightArray


@dataclass
class RegressionProcessor:
    """
    Unified interface over a fitted-on-demand regressor.

    Attributes
    ----------
    method : RegressionMethod
        The regression method this processor implements.
    estimator : RegressorLike
        The underlying estimator (structural type).
    """

    method: RegressionMethod
    estimator: RegressorLike
    _is_fitted: bool = field(default=False, init=False, repr=False)
    _monotonic_binder: MonotonicFeaturesBinder | None = field(
        default=None, init=False, repr=False
    )

    def fit(
        self,
        X: NumericArray,
        y: TargetArray,
        sample_weight: WeightArray | None = None,
    ) -> None:
        """
        Fit the regressor.

        Parameters
        ----------
        X : NumericArray
            The feature matrix with shape (n_samples, n_features).
        y : TargetArray
            The target values with shape (n_samples,).
        sample_weight : WeightArray | None
            Non-negative per-sample weights with shape (n_samples,); None to
            weight all samples equally. Feature scaling uses them when it can:
            standardization does, while scaling by ranges or quantiles does not.

        Raises
        ------
        TypeError
            If the features, targets, or weights are not numeric.
        ValueError
            If the data or the weights are invalid, or the method does not
            support weights.
        """
        self._is_fitted = False
        dataset: RegressionDataset = RegressionDataset(
            X=X, y=y, sample_weight=sample_weight
        )
        if self._monotonic_binder is None:
            self._monotonic_binder = MonotonicFeaturesBinder.find(self.estimator)
        n_features: int = cast(tuple[int, int], dataset.X.shape)[1]
        self._monotonic_binder.apply(self.estimator, n_features)
        SampleWeightRouter.fit(
            self.estimator, dataset.X, dataset.y, dataset.sample_weight
        )
        self._is_fitted = True

    @property
    def is_sample_weight_supported(self) -> bool:
        """
        Check whether fit accepts per-sample weights.

        Returns
        -------
        bool
            True if the method can be trained with weights.
        """
        return SampleWeightRouter.is_supported(self.estimator)

    def predict(self, X: NumericArray) -> FloatArray:
        """
        Predict target values.

        Parameters
        ----------
        X : NumericArray
            The feature matrix.

        Returns
        -------
        FloatArray
            The predicted values with shape (n_samples,).

        Raises
        ------
        NotFittedError
            If fit has not completed successfully yet.
        """
        if not self._is_fitted:
            raise NotFittedError("Processor is not fitted yet. Call fit() first.")
        return self.estimator.predict(X)

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Get the names of the columns of compute_outputs.

        Returns
        -------
        tuple[str, ...]
            Always ``("prediction",)``.
        """
        return ("prediction",)

    def compute_outputs(self, X: NumericArray) -> FloatArray:
        """
        Compute the model outputs that explanations attribute to features.

        Parameters
        ----------
        X : NumericArray
            The feature matrix.

        Returns
        -------
        FloatArray
            The predicted values with shape (n_samples, 1).

        Raises
        ------
        NotFittedError
            If fit has not completed successfully yet.
        """
        return np.asarray(self.predict(X), dtype=np.float64).reshape(-1, 1)

    def evaluate(
        self,
        X: NumericArray,
        y: TargetArray,
        sample_weight: WeightArray | None = None,
    ) -> RegressionMetricValues:
        """
        Measure the performance of the fitted regressor on labeled data.

        Parameters
        ----------
        X : NumericArray
            The feature matrix.
        y : TargetArray
            The true target values.
        sample_weight : WeightArray | None
            Non-negative per-sample weights of the metrics; None to weight all
            samples equally. Works for every method, whether or not it was
            trained with weights.

        Returns
        -------
        RegressionMetricValues
            The performance metrics.

        Raises
        ------
        NotFittedError
            If fit has not completed successfully yet.
        TypeError
            If the features, targets, or weights are not numeric.
        ValueError
            If the data or the weights are invalid.
        """
        dataset: RegressionDataset = RegressionDataset(
            X=X, y=y, sample_weight=sample_weight
        )
        return RegressionMetricValues.compute(
            y_true=dataset.y,
            y_pred=self.predict(dataset.X),
            sample_weight=dataset.sample_weight,
        )
