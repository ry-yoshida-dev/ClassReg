from __future__ import annotations

from dataclasses import dataclass

from array_type import FloatArray

from ..types import LabelArray


@dataclass(frozen=True)
class LinearFit:
    """
    Fitted state of a binary linear classifier.

    Attributes
    ----------
    classes : LabelArray
        The two class labels in sorted order; the second is the positive class.
    coefficients : FloatArray
        One coefficient per feature, with shape (n_features,).
    intercept : float
        The intercept; 0 when none is fitted.
    num_iterations : int
        Iterations the optimizer ran.
    """

    classes: LabelArray
    coefficients: FloatArray
    intercept: float
    num_iterations: int
