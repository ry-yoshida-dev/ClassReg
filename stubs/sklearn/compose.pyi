from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import RegressorMixin

class TransformedTargetRegressor(RegressorMixin):
    regressor: object
    transformer: object

    def __init__(
        self,
        regressor: object | None = None,
        *,
        transformer: object | None = None,
    ) -> None: ...
    def fit(self, X: ArrayLike, y: ArrayLike) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.floating]: ...
