from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from ....sample_weight.validator import SampleWeightValidator
from ..types import TargetArray, WeightArray


@dataclass(frozen=True)
class RegressionMetricValues:
    """
    Performance of a regressor on one set of samples.

    With sample weights, samples of weight 0 are left out and every other metric
    weights the errors, except ``max_error``, which has no weighted form.

    Attributes
    ----------
    num_samples : int
        Number of evaluated samples, those with a positive weight.
    mae : float
        Mean absolute error.
    mse : float
        Mean squared error.
    rmse : float
        Root mean squared error.
    median_absolute_error : float
        Median absolute error.
    max_error : float
        Largest absolute error.
    r2 : float | None
        Coefficient of determination; None when the targets are constant.
    explained_variance : float | None
        Explained variance score; None when the targets are constant.
    mape : float | None
        Mean absolute percentage error as a fraction; None when a target is zero.
    """

    num_samples: int
    mae: float
    mse: float
    rmse: float
    median_absolute_error: float
    max_error: float
    r2: float | None
    explained_variance: float | None
    mape: float | None

    @classmethod
    def compute(
        cls,
        y_true: TargetArray,
        y_pred: FloatArray,
        sample_weight: WeightArray | None = None,
    ) -> RegressionMetricValues:
        """
        Compute all metrics from true and predicted values.

        Parameters
        ----------
        y_true : TargetArray
            The true values with shape (n_samples,).
        y_pred : FloatArray
            The predicted values with shape (n_samples,).
        sample_weight : WeightArray | None
            Non-negative weights with shape (n_samples,), at least one of them
            positive; None to weight all samples equally.

        Returns
        -------
        RegressionMetricValues
            The computed metrics.

        Raises
        ------
        TypeError
            If the weights are not numeric.
        ValueError
            If the inputs are empty or misaligned, or a weight is negative or
            not finite or none is positive.
        """
        if y_true.ndim != 1 or y_true.size == 0:
            raise ValueError(f"y_true must be non-empty and 1-D, got {y_true.shape}")
        if y_pred.shape != y_true.shape:
            raise ValueError(
                f"y_pred must have shape {y_true.shape}, got {y_pred.shape}"
            )
        weights: WeightArray | None = None
        if sample_weight is not None:
            SampleWeightValidator.validate(sample_weight, y_true.shape)
            SampleWeightValidator.require_positive(sample_weight)
            is_evaluated: BoolArray = sample_weight > 0
            y_true = y_true[is_evaluated]
            y_pred = y_pred[is_evaluated]
            weights = sample_weight[is_evaluated]
        is_target_constant: bool = bool(np.all(np.equal(y_true, y_true[:1])))
        is_target_zero_present: bool = bool(np.any(np.equal(y_true, 0)))
        return cls(
            num_samples=y_true.size,
            mae=float(mean_absolute_error(y_true, y_pred, sample_weight=weights)),
            mse=float(mean_squared_error(y_true, y_pred, sample_weight=weights)),
            rmse=float(root_mean_squared_error(y_true, y_pred, sample_weight=weights)),
            median_absolute_error=float(
                median_absolute_error(y_true, y_pred, sample_weight=weights)
            ),
            max_error=float(max_error(y_true, y_pred)),
            r2=(
                None
                if is_target_constant
                else float(r2_score(y_true, y_pred, sample_weight=weights))
            ),
            explained_variance=(
                None
                if is_target_constant
                else float(
                    explained_variance_score(y_true, y_pred, sample_weight=weights)
                )
            ),
            mape=(
                None
                if is_target_zero_present
                else float(
                    mean_absolute_percentage_error(
                        y_true, y_pred, sample_weight=weights
                    )
                )
            ),
        )
