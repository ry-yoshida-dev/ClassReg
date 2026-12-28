from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import override

from array_type import NumericArray
from data_splitter import GroupArray, SplitterConfig, SplitterMethod

from ...evaluation import (
    EvaluableParametersLike,
    MetricLike,
    ModelComparison,
    SupervisedEvaluator,
)
from .dataset import RegressionDataset
from .method import RegressionMethod
from .method_config import RegressionMethodConfig
from .metrics import RegressionMetric, RegressionMetricValues
from .types import TargetArray, TargetScalar, WeightArray


@dataclass(frozen=True)
class RegressionEvaluator(SupervisedEvaluator[TargetScalar, RegressionMetricValues]):
    """
    Evaluator with shuffled k-fold splits and a mean baseline by default.

    Attributes
    ----------
    splitter : SplitterConfig
        The strategy that partitions the dataset.
    baseline : RegressionMethodConfig
        The reference model evaluated on the same splits.
    is_baseline_evaluated : bool
        Whether the baseline is evaluated; False to skip it.
    sample_weight_scope : SampleWeightScope
        Where per-sample weights apply, when they are given.
    """

    splitter: SplitterConfig = field(
        default_factory=lambda: SplitterConfig(SplitterMethod.K_FOLD)
    )
    baseline: RegressionMethodConfig = field(
        default_factory=lambda: RegressionMethodConfig(RegressionMethod.BASELINE)
    )

    @override
    def compare(
        self,
        candidates: Mapping[
            str, EvaluableParametersLike[TargetScalar, RegressionMetricValues]
        ],
        X: NumericArray,
        y: TargetArray,
        metric: MetricLike[RegressionMetricValues] = RegressionMetric.RMSE,
        sample_weight: WeightArray | None = None,
        groups: GroupArray | None = None,
    ) -> ModelComparison[RegressionMetricValues]:
        """
        Rank model configurations evaluated on identical splits.

        Parameters
        ----------
        candidates : Mapping[str, EvaluableParametersLike[TargetScalar, RegressionMetricValues]]
            The model configurations by name.
        X : NumericArray
            The feature matrix.
        y : TargetArray
            The target values.
        metric : MetricLike[RegressionMetricValues]
            The metric to rank by, using its mean over the test partitions.
        sample_weight : WeightArray | None
            Non-negative per-sample weights, applied as sample_weight_scope
            says; None to weight all samples equally.
        groups : GroupArray | None
            The group identifier of each sample, with shape (n_samples,);
            required by splitters that keep groups together or fix the test
            folds in advance, and ignored by the others.

        Returns
        -------
        ModelComparison[RegressionMetricValues]
            The candidates, best first.
        """
        return super().compare(candidates, X, y, metric, sample_weight, groups)

    @override
    def _build_dataset(
        self, X: NumericArray, y: TargetArray, sample_weight: WeightArray | None
    ) -> RegressionDataset:
        return RegressionDataset(X=X, y=y, sample_weight=sample_weight)

    @override
    def _list_metrics(self) -> tuple[MetricLike[RegressionMetricValues], ...]:
        return tuple(RegressionMetric)
