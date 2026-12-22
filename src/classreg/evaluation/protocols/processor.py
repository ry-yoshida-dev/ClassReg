"""Structural type for the processors that an evaluator trains."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from array_type import NumericArray
from numpy.typing import NDArray

from ...types import WeightArray
from .method import MethodLike


class EvaluableProcessorLike[TargetT: np.generic, MetricsT](Protocol):
    """
    Structural type for a processor that can be fitted and measured.
    """

    @property
    def method(self) -> MethodLike:
        """
        Get the method this processor implements.

        Returns
        -------
        MethodLike
            The method.
        """
        ...

    @property
    def is_sample_weight_supported(self) -> bool:
        """
        Check whether fit accepts per-sample weights.

        Returns
        -------
        bool
            True if the processor can be trained with weights.
        """
        ...

    def fit(
        self,
        X: NumericArray,
        y: NDArray[TargetT],
        sample_weight: WeightArray | None = None,
    ) -> None:
        """
        Fit the processor.

        Parameters
        ----------
        X : NumericArray
            The feature matrix.
        y : NDArray[TargetT]
            The targets.
        sample_weight : WeightArray | None
            The per-sample weights; None to weight all samples equally.
        """
        ...

    def evaluate(
        self,
        X: NumericArray,
        y: NDArray[TargetT],
        sample_weight: WeightArray | None = None,
    ) -> MetricsT:
        """
        Measure the fitted processor on labeled data.

        Parameters
        ----------
        X : NumericArray
            The feature matrix.
        y : NDArray[TargetT]
            The true targets.
        sample_weight : WeightArray | None
            The per-sample weights of the metrics; None to weight all samples
            equally.

        Returns
        -------
        MetricsT
            The performance metrics.
        """
        ...
