from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import ClassifierMixin

class LinearDiscriminantAnalysis(ClassifierMixin):
    solver: str
    shrinkage: float | None

    def __init__(
        self,
        solver: str = "svd",
        shrinkage: float | None = None,
        tol: float = 1e-4,
    ) -> None: ...
    def fit(self, X: ArrayLike, y: ArrayLike) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.integer | np.bool_ | np.str_]: ...
    def predict_proba(self, X: ArrayLike) -> NDArray[np.floating]: ...

class QuadraticDiscriminantAnalysis(ClassifierMixin):
    reg_param: float

    def __init__(
        self,
        *,
        reg_param: float = 0.0,
        tol: float = 1e-4,
    ) -> None: ...
    def fit(self, X: ArrayLike, y: ArrayLike) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.integer | np.bool_ | np.str_]: ...
    def predict_proba(self, X: ArrayLike) -> NDArray[np.floating]: ...
