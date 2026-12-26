from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator


@dataclass(frozen=True)
class MonotonicFeatures:
    """
    Features along which a model's prediction may only rise or only fall.

    For regression the prediction is the predicted value. For classification it
    is the score of the positive class, the later of the two labels in sorted
    order, so constraints apply to binary classification only. Features not
    listed are unconstrained.

    Attributes
    ----------
    increasing : tuple[int, ...]
        Column indices along which the prediction never falls.
    decreasing : tuple[int, ...]
        Column indices along which the prediction never rises.
    """

    increasing: tuple[int, ...] = ()
    decreasing: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(
            **{f"increasing[{i}]": index for i, index in enumerate(self.increasing)},
            **{f"decreasing[{i}]": index for i, index in enumerate(self.decreasing)},
        )
        indices: tuple[int, ...] = self.increasing + self.decreasing
        if any(index < 0 for index in indices):
            raise ValueError("monotonic feature indices must be non-negative")
        if len(set(indices)) != len(indices):
            raise ValueError(
                "a feature may appear only once across increasing and decreasing"
            )

    @property
    def is_constrained(self) -> bool:
        """
        Check whether any feature is constrained.

        Returns
        -------
        bool
            True when at least one feature is listed.
        """
        return bool(self.increasing or self.decreasing)

    def to_estimator_parameter(self) -> MonotonicFeatures | None:
        """
        Get the value to give an estimator as ``monotonic_cst``.

        ``MonotonicFeaturesBinding`` replaces it with per-feature constraints
        when the estimator is fitted.

        Returns
        -------
        MonotonicFeatures | None
            These features, or None when no feature is constrained.
        """
        return self if self.is_constrained else None

    def to_estimator_argument(self, n_features: int) -> list[int]:
        """
        Convert to the scikit-learn ``monotonic_cst`` argument for a feature count.

        Parameters
        ----------
        n_features : int
            Number of columns of the training features.

        Returns
        -------
        list[int]
            One entry per feature: 1 for increasing, -1 for decreasing and 0
            for unconstrained.

        Raises
        ------
        ValueError
            If an index is not below n_features.
        """
        indices: tuple[int, ...] = self.increasing + self.decreasing
        if indices and max(indices) >= n_features:
            raise ValueError(
                f"monotonic feature index {max(indices)} is out of range for {n_features} features"
            )
        signs: list[int] = [0] * n_features
        for index in self.increasing:
            signs[index] = 1
        for index in self.decreasing:
            signs[index] = -1
        return signs
