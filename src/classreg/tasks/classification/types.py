"""Type aliases for classification data."""

from __future__ import annotations

import numpy as np
from array_type import BoolArray, FloatArray, IndexArray, NumericArray
from numpy.typing import NDArray

from ...types import GroupArray, WeightArray

type LabelScalar = np.integer | np.bool_ | np.str_
type LabelArray = NDArray[LabelScalar]
type CountArray = NDArray[np.int64]
type ClassLabel = int | str

__all__ = [
    "BoolArray",
    "ClassLabel",
    "CountArray",
    "FloatArray",
    "GroupArray",
    "IndexArray",
    "LabelArray",
    "LabelScalar",
    "NumericArray",
    "WeightArray",
]
