from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from . import maskers as maskers

class Explanation:
    values: NDArray[np.float64]
    base_values: NDArray[np.float64]
    data: NDArray[np.float64]
    feature_names: list[str] | None
    def __init__(
        self,
        values: NDArray[np.floating],
        base_values: NDArray[np.floating] | None = None,
        data: NDArray[np.floating] | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> None: ...

class Explainer:
    def __init__(
        self,
        model: Callable[[NDArray[np.float64]], NDArray[np.floating]],
        masker: maskers.Independent,
        *,
        seed: int | None = None,
    ) -> None: ...
    def __call__(
        self,
        X: NDArray[np.floating],
        *,
        max_evals: int | Literal["auto"] = "auto",
        silent: bool = False,
    ) -> Explanation: ...
