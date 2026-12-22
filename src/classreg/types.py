"""Type aliases shared by classification and regression."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

type WeightArray = NDArray[np.integer | np.floating]
type GroupArray = NDArray[np.integer | np.str_]
