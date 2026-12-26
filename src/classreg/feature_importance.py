from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import FloatArray, IndexArray

from .formatting.text_table import TextTable


@dataclass(frozen=True, eq=False)
class FeatureImportance:
    """
    Importance of each feature, observed one or more times.

    Larger values mean a more important feature. What one observation is
    depends on the measure: one shuffle of one test partition for permutation
    importance, or one explained sample for SHAP.

    Attributes
    ----------
    measure : str
        What the observations quantify, shown as the header of format_table.
    feature_names : tuple[str, ...]
        The unique feature names, in the column order of the feature matrix.
    observations : FloatArray
        The read-only observations with shape (n_features, n_observations).

    Raises
    ------
    ValueError
        If the names are not unique, or the observations are not a finite
        non-empty matrix with one row per feature.
    """

    measure: str
    feature_names: tuple[str, ...]
    observations: FloatArray

    def __post_init__(self) -> None:
        observations: FloatArray = np.array(self.observations, dtype=np.float64)
        num_features: int = len(self.feature_names)
        if len(set(self.feature_names)) != num_features:
            raise ValueError("feature_names must be unique")
        if (
            observations.ndim != 2
            or observations.shape[0] != num_features
            or observations.shape[1] == 0
        ):
            raise ValueError(
                f"observations must have shape ({num_features}, n_observations) with n_observations > 0, got {observations.shape}"
            )
        if not np.all(np.isfinite(observations)):
            raise ValueError("observations must be finite")
        observations.setflags(write=False)
        object.__setattr__(self, "feature_names", tuple(self.feature_names))
        object.__setattr__(self, "observations", observations)

    @staticmethod
    def build_feature_names(
        feature_names: Sequence[str] | None, num_features: int
    ) -> tuple[str, ...]:
        """
        Resolve the names of the columns of a feature matrix.

        Parameters
        ----------
        feature_names : Sequence[str] | None
            The given names; None to name the columns ``x0``, ``x1``, and so on.
        num_features : int
            The number of columns.

        Returns
        -------
        tuple[str, ...]
            One name per column.

        Raises
        ------
        ValueError
            If the given names do not match the number of columns.
        """
        if feature_names is None:
            return tuple(f"x{position}" for position in range(num_features))
        if len(feature_names) != num_features:
            raise ValueError(
                f"got {len(feature_names)} feature names for {num_features} features"
            )
        return tuple(feature_names)

    @property
    def num_observations(self) -> int:
        """
        Get the number of observations per feature.

        Returns
        -------
        int
            The number of observations.
        """
        return cast(tuple[int, int], self.observations.shape)[1]

    @property
    def mean(self) -> FloatArray:
        """
        Get the mean importance of each feature.

        Returns
        -------
        FloatArray
            The means with shape (n_features,), in the order of feature_names.
        """
        return np.mean(self.observations, axis=1)

    @property
    def std(self) -> FloatArray | None:
        """
        Get the sample standard deviation of each feature's importance.

        Returns
        -------
        FloatArray | None
            The standard deviations with shape (n_features,); None with a
            single observation, where the variability is unknown rather than
            zero.
        """
        if self.num_observations < 2:
            return None
        return np.std(self.observations, axis=1, ddof=1)

    def get_ranking(self) -> tuple[str, ...]:
        """
        Order the features from most to least important by mean.

        Returns
        -------
        tuple[str, ...]
            The feature names; ties keep the column order.
        """
        return tuple(self.feature_names[position] for position in self._rank())

    def get_mean(self, feature_name: str) -> float:
        """
        Get the mean importance of one feature.

        Parameters
        ----------
        feature_name : str
            The feature name.

        Returns
        -------
        float
            The mean importance.

        Raises
        ------
        KeyError
            If the feature is unknown.
        """
        if feature_name not in self.feature_names:
            raise KeyError(feature_name)
        position: int = self.feature_names.index(feature_name)
        return cast(list[float], self.mean.tolist())[position]

    def combine(self, other: FeatureImportance) -> FeatureImportance:
        """
        Pool the observations of two results for the same features and measure.

        Parameters
        ----------
        other : FeatureImportance
            The other result.

        Returns
        -------
        FeatureImportance
            The result with the observations of both.

        Raises
        ------
        ValueError
            If the measures or feature names differ.
        """
        if other.measure != self.measure:
            raise ValueError(f"cannot combine {self.measure!r} with {other.measure!r}")
        if other.feature_names != self.feature_names:
            raise ValueError("cannot combine results for different features")
        return FeatureImportance(
            measure=self.measure,
            feature_names=self.feature_names,
            observations=np.hstack([self.observations, other.observations]),
        )

    def format_table(self, limit: int | None = None) -> str:
        """
        Format the features as a plain text table, most important first.

        Parameters
        ----------
        limit : int | None
            The maximum number of features to list; None to list all.

        Returns
        -------
        str
            The table of rank, feature, and mean, with the standard deviation
            when there are several observations.

        Raises
        ------
        ValueError
            If limit is not positive.
        """
        if limit is not None and limit <= 0:
            raise ValueError("limit must be greater than 0 when set")
        mean: FloatArray = self.mean
        std: FloatArray | None = self.std
        positions: list[int] = self._rank()[:limit]
        rows: tuple[tuple[str, str, str], ...] = tuple(
            (
                str(rank),
                self.feature_names[position],
                f"{mean[position]:.4f}"
                if std is None
                else f"{mean[position]:.4f} ± {std[position]:.4f}",
            )
            for rank, position in enumerate(positions, start=1)
        )
        return TextTable(header=("rank", "feature", self.measure), rows=rows).render()

    def _rank(self) -> list[int]:
        order: IndexArray = np.argsort(-self.mean, kind="stable")
        return cast(list[int], order.tolist())
