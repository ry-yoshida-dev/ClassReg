from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .features import MonotonicFeatures

_PARAMETER = "monotonic_cst"


@runtime_checkable
class _ParameterizedEstimator(Protocol):
    def get_params(self, deep: bool = True) -> dict[str, object]: ...

    def set_params(self, **params: object) -> object: ...


@dataclass(frozen=True)
class MonotonicFeaturesBinder:
    """
    Binds monotonic features to an estimator, expanding them once the feature count is known.

    scikit-learn needs one constraint per feature, which is known only when
    fitting. Parameters therefore pass ``MonotonicFeatures`` as
    ``monotonic_cst``; the binder finds them anywhere in the estimator's
    parameters, including inside pipelines and ensembles, and replaces them
    with per-feature constraints before each fit.

    Attributes
    ----------
    parameters : dict[str, MonotonicFeatures]
        The monotonic features of each nested parameter name.
    """

    parameters: dict[str, MonotonicFeatures]

    @classmethod
    def find(cls, estimator: object) -> MonotonicFeaturesBinder:
        """
        Collect the monotonic features in an estimator's parameters.

        Parameters
        ----------
        estimator : object
            An unfitted scikit-learn estimator.

        Returns
        -------
        MonotonicFeaturesBinder
            The binder; empty when no parameter holds monotonic features.
        """
        if not isinstance(estimator, _ParameterizedEstimator):
            return cls(parameters={})
        return cls(
            parameters={
                name: value
                for name, value in estimator.get_params(deep=True).items()
                if isinstance(value, MonotonicFeatures)
                and (name == _PARAMETER or name.endswith(f"__{_PARAMETER}"))
            }
        )

    def apply(self, estimator: object, n_features: int) -> None:
        """
        Set per-feature constraints for a feature count.

        Parameters
        ----------
        estimator : object
            The estimator the binder was built from.
        n_features : int
            Number of columns of the training features.

        Raises
        ------
        ValueError
            If an index is not below n_features.
        """
        if not self.parameters or not isinstance(estimator, _ParameterizedEstimator):
            return
        _ = estimator.set_params(
            **{
                name: features.to_estimator_argument(n_features)
                for name, features in self.parameters.items()
            }
        )
