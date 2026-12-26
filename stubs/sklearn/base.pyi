from typing import Self

from numpy.typing import ArrayLike

class BaseEstimator:
    def get_params(self, deep: bool = True) -> dict[str, object]: ...
    def set_params(self, **params: object) -> Self: ...

class ClassifierMixin:
    def score(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> float: ...

class RegressorMixin:
    def score(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> float: ...

def clone[EstimatorT](estimator: EstimatorT, *, safe: bool = True) -> EstimatorT: ...
