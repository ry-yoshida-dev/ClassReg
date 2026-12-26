from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import ClassifierMixin, RegressorMixin

from classreg.hyperparameters.monotonicity import MonotonicFeatures

class DecisionTreeClassifier(ClassifierMixin):
    criterion: str
    max_depth: int | None

    def __init__(
        self,
        *,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: int | None = None,
        max_leaf_nodes: int | None = None,
        class_weight: Literal["balanced"] | None = None,
        ccp_alpha: float = 0.0,
        monotonic_cst: list[int] | MonotonicFeatures | None = None,
    ) -> None: ...
    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.integer | np.bool_ | np.str_]: ...
    def predict_proba(self, X: ArrayLike) -> NDArray[np.floating]: ...

class DecisionTreeRegressor(RegressorMixin):
    criterion: str
    max_depth: int | None

    def __init__(
        self,
        *,
        criterion: str = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: int | None = None,
        max_leaf_nodes: int | None = None,
        ccp_alpha: float = 0.0,
        monotonic_cst: list[int] | MonotonicFeatures | None = None,
    ) -> None: ...
    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.floating]: ...

class ExtraTreeClassifier(ClassifierMixin):
    criterion: str
    max_features: str | None

    def __init__(
        self,
        *,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: str | None = None,
        random_state: int | None = None,
        max_leaf_nodes: int | None = None,
        ccp_alpha: float = 0.0,
        class_weight: Literal["balanced"] | None = None,
        monotonic_cst: list[int] | MonotonicFeatures | None = None,
    ) -> None: ...
    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.integer | np.bool_ | np.str_]: ...
    def predict_proba(self, X: ArrayLike) -> NDArray[np.floating]: ...

class ExtraTreeRegressor(RegressorMixin):
    criterion: str
    max_features: str | None

    def __init__(
        self,
        *,
        criterion: str = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: str | None = None,
        random_state: int | None = None,
        max_leaf_nodes: int | None = None,
        ccp_alpha: float = 0.0,
        monotonic_cst: list[int] | MonotonicFeatures | None = None,
    ) -> None: ...
    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self: ...
    def predict(self, X: ArrayLike) -> NDArray[np.floating]: ...
