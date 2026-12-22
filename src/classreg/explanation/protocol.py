"""Structural type for the processors that explainers attribute outputs of."""

from __future__ import annotations

from typing import Protocol

from array_type import FloatArray, NumericArray


class ExplainableProcessorLike(Protocol):
    """
    Structural type for a fitted processor with named numeric outputs.

    Regression processors output one prediction; classification processors
    output one score per class.
    """

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Get the names of the output columns.

        Returns
        -------
        tuple[str, ...]
            One name per column of compute_outputs.
        """
        ...

    def compute_outputs(self, X: NumericArray) -> FloatArray:
        """
        Compute the outputs to attribute to features.

        Parameters
        ----------
        X : NumericArray
            The feature matrix.

        Returns
        -------
        FloatArray
            The outputs with shape (n_samples, n_outputs).
        """
        ...
