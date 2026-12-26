from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import ClassifierMixin, RegressorMixin

from .kernels import Kernel

class GaussianProcessRegressor(RegressorMixin):
    kernel: Kernel | None
    normalize_y: bool

    def __init__(
        self,
        kernel: Kernel | None = None,
        *,
        alpha: float = 1e-10,
        n_restarts_optimizer: int = 0,
        normalize_y: bool = False,
        random_state: int | None = None,
    ) -> None: ...
    def fit(self, X: ArrayLike, y: ArrayLike) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.floating]: ...

class GaussianProcessClassifier(ClassifierMixin):
    kernel: Kernel | None
    max_iter_predict: int

    def __init__(
        self,
        kernel: Kernel | None = None,
        *,
        n_restarts_optimizer: int = 0,
        max_iter_predict: int = 100,
        random_state: int | None = None,
        n_jobs: int | None = None,
    ) -> None: ...
    def fit(self, X: ArrayLike, y: ArrayLike) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.integer | np.bool_ | np.str_]: ...
    def predict_proba(self, X: ArrayLike) -> NDArray[np.floating]: ...
