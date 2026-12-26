from __future__ import annotations

import numpy as np

from ..types import WeightArray


class SampleWeightValidator:
    """
    Runtime checks of per-sample weights.

    A weight scales a sample's contribution, so it must be a finite,
    non-negative number. Weights that are all zero are valid data, as in a
    partition of samples that only some folds use, but nothing can be fitted
    or measured on them.
    """

    @staticmethod
    def validate(sample_weight: WeightArray, shape: tuple[int, ...]) -> None:
        """
        Check that weights are numeric, finite, non-negative, and aligned.

        Parameters
        ----------
        sample_weight : WeightArray
            The per-sample weights.
        shape : tuple[int, ...]
            The shape of the targets the weights belong to.

        Raises
        ------
        TypeError
            If the weights are not numeric.
        ValueError
            If the weights do not have the given shape, or a weight is
            negative, NaN, or infinite.
        """
        if not np.issubdtype(sample_weight.dtype, np.integer) and not np.issubdtype(
            sample_weight.dtype, np.floating
        ):
            raise TypeError(
                f"sample_weight must be numeric, got dtype {sample_weight.dtype}"
            )
        if sample_weight.shape != shape:
            raise ValueError(
                f"sample_weight must have shape {shape}, got {sample_weight.shape}"
            )
        if not np.all(np.isfinite(sample_weight)):
            raise ValueError("sample_weight must not contain NaN or infinite values")
        if np.any(sample_weight < 0):
            raise ValueError("sample_weight must be non-negative")

    @staticmethod
    def require_positive(sample_weight: WeightArray) -> None:
        """
        Check that at least one weight is positive.

        Parameters
        ----------
        sample_weight : WeightArray
            The per-sample weights.

        Raises
        ------
        ValueError
            If no weight is positive.
        """
        if not np.any(sample_weight > 0):
            raise ValueError("sample_weight must contain at least one positive weight")
