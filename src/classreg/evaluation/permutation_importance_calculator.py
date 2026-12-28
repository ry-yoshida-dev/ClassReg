from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import FloatArray, NumericArray
from numpy.typing import NDArray
from parameter_validator import ParameterValidator

from ..feature_importance import FeatureImportance
from ..hyperparameters.random_state import DEFAULT_RANDOM_STATE
from ..types import WeightArray
from .protocols import EvaluableProcessorLike, MetricLike


@dataclass(frozen=True)
class PermutationImportanceCalculator[MetricsT]:
    """
    How much a metric worsens when the values of one feature are shuffled.

    Shuffling a column breaks its relation to the target while keeping its
    distribution, so the worsening measures how much the fitted model relies on
    that feature. Measure it on held-out data: on training data it reflects
    overfitting as well. Correlated features share their importance, so each of
    them can look unimportant although together they are not.

    Attributes
    ----------
    metric : MetricLike[MetricsT]
        The metric whose worsening is measured; positive importance means the
        metric gets worse, regardless of its direction.
    n_repeats : int
        Number of shuffles per feature.
    feature_names : tuple[str, ...] | None
        Names of the feature columns; None to name them ``x0``, ``x1``, ...
    random_state : int | None
        Seed for the shuffles.

    Raises
    ------
    TypeError
        If an integer parameter is not an integer.
    ValueError
        If n_repeats is not positive.
    """

    metric: MetricLike[MetricsT]
    n_repeats: int = 5
    feature_names: tuple[str, ...] | None = None
    random_state: int | None = DEFAULT_RANDOM_STATE

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(
            n_repeats=self.n_repeats, random_state=self.random_state
        )
        if self.n_repeats <= 0:
            raise ValueError("n_repeats must be greater than 0")
        if self.feature_names is not None:
            object.__setattr__(self, "feature_names", tuple(self.feature_names))

    @property
    def measure(self) -> str:
        """
        Get the name of the measured quantity.

        Returns
        -------
        str
            The name, which includes the metric.
        """
        return f"permutation importance ({self.metric.value})"

    def compute[TargetT: np.generic](
        self,
        processor: EvaluableProcessorLike[TargetT, MetricsT],
        X: NumericArray,
        y: NDArray[TargetT],
        sample_weight: WeightArray | None = None,
    ) -> FeatureImportance:
        """
        Measure the importance of each feature for a fitted processor.

        Parameters
        ----------
        processor : EvaluableProcessorLike[TargetT, MetricsT]
            The fitted processor.
        X : NumericArray
            The feature matrix with shape (n_samples, n_features), ideally
            held out from training.
        y : NDArray[TargetT]
            The targets.
        sample_weight : WeightArray | None
            The per-sample weights of the metric; None to weight all samples
            equally.

        Returns
        -------
        FeatureImportance
            One observation per shuffle.

        Raises
        ------
        ValueError
            If X is not a matrix, the feature names do not match its columns,
            the data is invalid for the processor, or the metric is undefined
            on this data.
        NotFittedError
            If the processor is not fitted.
        """
        features: NumericArray = np.asarray(X)
        if features.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {features.shape}")
        num_samples: int
        num_features: int
        num_samples, num_features = cast(tuple[int, int], features.shape)
        feature_names: tuple[str, ...] = FeatureImportance.build_feature_names(
            self.feature_names, num_features
        )
        reference: float = self._score(processor, features, y, sample_weight)
        rng: np.random.Generator = np.random.default_rng(self.random_state)
        shuffled: NumericArray = features.copy()
        observations: FloatArray = np.empty(
            (num_features, self.n_repeats), dtype=np.float64
        )
        for feature in range(num_features):
            column: NumericArray = features[:, feature]
            for repeat in range(self.n_repeats):
                shuffled[:, feature] = column[rng.permutation(num_samples)]
                score: float = self._score(processor, shuffled, y, sample_weight)
                observations[feature, repeat] = (
                    reference - score
                    if self.metric.is_higher_better
                    else score - reference
                )
            shuffled[:, feature] = column
        return FeatureImportance(
            measure=self.measure,
            feature_names=feature_names,
            observations=observations,
        )

    def _score[TargetT: np.generic](
        self,
        processor: EvaluableProcessorLike[TargetT, MetricsT],
        X: NumericArray,
        y: NDArray[TargetT],
        sample_weight: WeightArray | None,
    ) -> float:
        value: float | None = self.metric.read_from(
            processor.evaluate(X, y, sample_weight)
        )
        if value is None:
            raise ValueError(
                f"{self.metric.value} is undefined on this data, so it cannot measure permutation importance"
            )
        return value
