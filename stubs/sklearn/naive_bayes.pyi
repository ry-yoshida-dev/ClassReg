from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import ClassifierMixin

class GaussianNB(ClassifierMixin):
    var_smoothing: float

    def __init__(self, *, var_smoothing: float = 1e-9) -> None: ...
    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.integer | np.bool_ | np.str_]: ...
    def predict_proba(self, X: ArrayLike) -> NDArray[np.floating]: ...

class BernoulliNB(ClassifierMixin):
    alpha: float
    binarize: float | None

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        binarize: float | None = 0.0,
        fit_prior: bool = True,
    ) -> None: ...
    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.integer | np.bool_ | np.str_]: ...
    def predict_proba(self, X: ArrayLike) -> NDArray[np.floating]: ...

class MultinomialNB(ClassifierMixin):
    alpha: float

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        fit_prior: bool = True,
    ) -> None: ...
    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.integer | np.bool_ | np.str_]: ...
    def predict_proba(self, X: ArrayLike) -> NDArray[np.floating]: ...

class ComplementNB(ClassifierMixin):
    alpha: float
    norm: bool

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        fit_prior: bool = True,
        norm: bool = False,
    ) -> None: ...
    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.integer | np.bool_ | np.str_]: ...
    def predict_proba(self, X: ArrayLike) -> NDArray[np.floating]: ...

class CategoricalNB(ClassifierMixin):
    alpha: float
    min_categories: int | None

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        fit_prior: bool = True,
        min_categories: int | None = None,
    ) -> None: ...
    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.integer | np.bool_ | np.str_]: ...
    def predict_proba(self, X: ArrayLike) -> NDArray[np.floating]: ...
