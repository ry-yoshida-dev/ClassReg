from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import ClassifierMixin, RegressorMixin

class KNeighborsClassifier(ClassifierMixin):
    n_neighbors: int
    weights: str
    metric: str

    def __init__(
        self,
        n_neighbors: int = 5,
        *,
        weights: str = "uniform",
        algorithm: str = "auto",
        leaf_size: int = 30,
        metric: str = "minkowski",
        n_jobs: int | None = None,
    ) -> None: ...
    def fit(self, X: ArrayLike, y: ArrayLike) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.integer | np.bool_ | np.str_]: ...
    def predict_proba(self, X: ArrayLike) -> NDArray[np.floating]: ...

class KNeighborsRegressor(RegressorMixin):
    n_neighbors: int
    weights: str
    metric: str

    def __init__(
        self,
        n_neighbors: int = 5,
        *,
        weights: str = "uniform",
        algorithm: str = "auto",
        leaf_size: int = 30,
        metric: str = "minkowski",
        n_jobs: int | None = None,
    ) -> None: ...
    def fit(self, X: ArrayLike, y: ArrayLike) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.floating]: ...

class NearestCentroid(ClassifierMixin):
    shrink_threshold: float | None
    priors: str

    def __init__(
        self,
        metric: str = "euclidean",
        *,
        shrink_threshold: float | None = None,
        priors: str = "uniform",
    ) -> None: ...
    def fit(self, X: ArrayLike, y: ArrayLike) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.integer | np.bool_ | np.str_]: ...
    def predict_proba(self, X: ArrayLike) -> NDArray[np.floating]: ...

class RadiusNeighborsClassifier(ClassifierMixin):
    radius: float
    outlier_label: str | None

    def __init__(
        self,
        radius: float = 1.0,
        *,
        weights: str = "uniform",
        algorithm: str = "auto",
        leaf_size: int = 30,
        metric: str = "minkowski",
        outlier_label: str | None = None,
        n_jobs: int | None = None,
    ) -> None: ...
    def fit(self, X: ArrayLike, y: ArrayLike) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.integer | np.bool_ | np.str_]: ...
    def predict_proba(self, X: ArrayLike) -> NDArray[np.floating]: ...

class RadiusNeighborsRegressor(RegressorMixin):
    radius: float
    weights: str

    def __init__(
        self,
        radius: float = 1.0,
        *,
        weights: str = "uniform",
        algorithm: str = "auto",
        leaf_size: int = 30,
        metric: str = "minkowski",
        n_jobs: int | None = None,
    ) -> None: ...
    def fit(self, X: ArrayLike, y: ArrayLike) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.floating]: ...
