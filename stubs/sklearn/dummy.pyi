from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import ClassifierMixin, RegressorMixin

class DummyClassifier(ClassifierMixin):
    strategy: str

    def __init__(
        self,
        *,
        strategy: str = "prior",
        random_state: int | None = None,
    ) -> None: ...
    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.integer | np.bool_ | np.str_]: ...
    def predict_proba(self, X: ArrayLike) -> NDArray[np.floating]: ...

class DummyRegressor(RegressorMixin):
    strategy: str

    def __init__(self, *, strategy: str = "mean") -> None: ...
    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.floating]: ...
