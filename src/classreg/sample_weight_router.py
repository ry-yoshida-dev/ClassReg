from __future__ import annotations

from typing import Protocol, cast

import numpy as np
from array_type import NumericArray
from numpy.typing import NDArray
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import has_fit_parameter

from .sample_weight_validator import SampleWeightValidator
from .types import WeightArray

_SAMPLE_WEIGHT: str = "sample_weight"


class _WeightedFittable(Protocol):
    def fit(
        self, X: NumericArray, y: NDArray[np.generic], **params: WeightArray
    ) -> object: ...


class SampleWeightRouter:
    """
    Passes per-sample weights to the estimators that consume them.

    Feature scaling wraps estimators in a pipeline, which accepts weights only
    when they are addressed to its steps by name. The final step must accept
    them; earlier steps get them when they accept them too, so that a weight of
    2 counts like a duplicated sample in standardization as well, and are
    fitted unweighted otherwise.

    Whether an estimator accepts weights is read from the signature of its
    ``fit``; wrappers that forward weights to an inner regressor, such as a
    target transformation, are judged by that regressor. Ensembles that pass
    weights on to their members, such as bagging, can still reject them when
    fitted if a member does not support them.
    """

    @staticmethod
    def is_supported(estimator: object) -> bool:
        """
        Check whether an estimator can be fitted with per-sample weights.

        Parameters
        ----------
        estimator : object
            The estimator or pipeline.

        Returns
        -------
        bool
            True if its final estimator accepts ``sample_weight`` in ``fit``.
        """
        return SampleWeightRouter._has_weight_parameter(
            SampleWeightRouter._find_consumer(estimator)
        )

    @staticmethod
    def fit(
        estimator: object,
        X: NumericArray,
        y: NDArray[np.generic],
        sample_weight: WeightArray | None,
    ) -> None:
        """
        Fit an estimator, with weights if given.

        Parameters
        ----------
        estimator : object
            The estimator or pipeline, which must have a ``fit`` method.
        X : NumericArray
            The feature matrix.
        y : NDArray[np.generic]
            The targets.
        sample_weight : WeightArray | None
            The per-sample weights; None to fit without them.

        Raises
        ------
        ValueError
            If weights are given and none of them is positive, or the
            estimator does not support them.
        """
        fittable: _WeightedFittable = cast(_WeightedFittable, estimator)
        if sample_weight is None:
            _ = fittable.fit(X, y)
            return
        SampleWeightValidator.require_positive(sample_weight)
        consumer: object = SampleWeightRouter._find_consumer(estimator)
        if not SampleWeightRouter._has_weight_parameter(consumer):
            raise ValueError(
                f"{type(consumer).__name__} does not support sample_weight"
            )
        if not isinstance(estimator, Pipeline):
            _ = fittable.fit(X, y, sample_weight=sample_weight)
            return
        steps: list[tuple[str, object]] = estimator.steps
        params: dict[str, WeightArray] = {
            f"{name}__{_SAMPLE_WEIGHT}": sample_weight
            for name, step in steps
            if SampleWeightRouter._has_weight_parameter(step)
        }
        _ = fittable.fit(X, y, **params)

    @staticmethod
    def _find_consumer(estimator: object) -> object:
        if isinstance(estimator, Pipeline):
            steps: list[tuple[str, object]] = estimator.steps
            return steps[-1][1]
        return estimator

    @staticmethod
    def _has_weight_parameter(estimator: object) -> bool:
        if isinstance(estimator, TransformedTargetRegressor):
            return SampleWeightRouter._has_weight_parameter(estimator.regressor)
        return has_fit_parameter(estimator, _SAMPLE_WEIGHT)
