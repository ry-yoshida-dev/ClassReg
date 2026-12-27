from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from array_type import NumericArray
from data_splitter import DataSplit, GroupArray, SplitterConfig
from numpy.typing import NDArray
from parameter_validator import ParameterValidator

from ..dataset import SupervisedDataset
from ..feature_importance import FeatureImportance
from ..types import WeightArray
from .comparison import ModelComparison
from .fold import FoldEvaluation
from .metric_summary import MetricSummary
from .model_evaluation import ModelEvaluation
from .permutation_importance_calculator import PermutationImportanceCalculator
from .protocols import EvaluableParametersLike, EvaluableProcessorLike, MetricLike
from .ranked_model import RankedModel
from .report import EvaluationReport
from .sample_weight_scope import SampleWeightScope


@dataclass(frozen=True)
class SupervisedEvaluator[TargetT: np.generic, MetricsT](ABC):
    """
    Estimates generalization performance by training on splits of a dataset.

    Each fold builds a fresh processor from the parameters, so nothing carries
    over between folds and all preprocessing is fitted on training samples only.

    Repeated splitters test overlapping partitions, so the standard deviation of
    a summary is not that of independent runs. Leave-one-out test folds hold a
    single sample, so metrics that need several samples or classes, such as
    ``r2`` and ``roc_auc``, are undefined there.

    Attributes
    ----------
    splitter : SplitterConfig
        The strategy that partitions the dataset.
    baseline : EvaluableParametersLike[TargetT, MetricsT]
        The reference model evaluated on the same splits.
    is_baseline_evaluated : bool
        Whether the baseline is evaluated; False to skip it.
    sample_weight_scope : SampleWeightScope
        Where per-sample weights apply, when they are given.

    Raises
    ------
    TypeError
        If splitter is not a SplitterConfig, is_baseline_evaluated is not a
        boolean, or sample_weight_scope is not a SampleWeightScope.
    """

    splitter: SplitterConfig
    baseline: EvaluableParametersLike[TargetT, MetricsT]
    is_baseline_evaluated: bool = True
    sample_weight_scope: SampleWeightScope = SampleWeightScope.TRAINING_AND_EVALUATION

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(SplitterConfig, splitter=self.splitter)
        ParameterValidator.require_booleans(
            is_baseline_evaluated=self.is_baseline_evaluated
        )
        ParameterValidator.require_instances(
            SampleWeightScope, sample_weight_scope=self.sample_weight_scope
        )

    def evaluate(
        self,
        parameters: EvaluableParametersLike[TargetT, MetricsT],
        X: NumericArray,
        y: NDArray[TargetT],
        importance_calculator: PermutationImportanceCalculator[MetricsT] | None = None,
        sample_weight: WeightArray | None = None,
        groups: GroupArray | None = None,
    ) -> EvaluationReport[MetricsT]:
        """
        Evaluate one model configuration.

        Parameters
        ----------
        parameters : EvaluableParametersLike[TargetT, MetricsT]
            The model configuration.
        X : NumericArray
            The feature matrix.
        y : NDArray[TargetT]
            The targets.
        importance_calculator : PermutationImportanceCalculator[MetricsT] | None
            The permutation importance to measure on each test partition, with
            the model fitted on that fold; None to skip it. Folds where its
            metric is undefined are left out.
        sample_weight : WeightArray | None
            Non-negative per-sample weights, applied as sample_weight_scope
            says; None to weight all samples equally.
        groups : GroupArray | None
            The group identifier of each sample, with shape (n_samples,);
            required by splitters that keep groups together or fix the test
            folds in advance, and ignored by the others.

        Returns
        -------
        EvaluationReport[MetricsT]
            The per-fold results and the baseline.

        Raises
        ------
        ValueError
            If the data is invalid, groups are missing or invalid for the
            splitter, a split cannot be trained and tested on, the importance
            metric is undefined in every test partition, or weights are given
            and the model or the baseline does not support them, or a fold has
            no positive weight where it needs one, both detected before any
            training.
        TypeError
            If groups do not hold integer or string identifiers.
        """
        dataset: SupervisedDataset[TargetT] = self._build_dataset(X, y, sample_weight)
        processor: EvaluableProcessorLike[TargetT, MetricsT] = (
            parameters.build_processor()
        )
        self._validate_weight_support({processor.method.value: processor}, dataset)
        splits: tuple[DataSplit, ...] = self._split(dataset, groups)
        self._validate_split_weights(dataset, splits)
        model: ModelEvaluation[MetricsT] = self._evaluate_on_splits(
            parameters, dataset, splits, importance_calculator
        )
        if importance_calculator is not None and model.feature_importance is None:
            raise ValueError(
                f"{importance_calculator.metric.value} is undefined in every test partition, so it cannot measure permutation importance"
            )
        return EvaluationReport(
            model=model,
            baseline=self._evaluate_baseline(dataset, splits),
            metrics=self._list_metrics(),
        )

    def compare(
        self,
        candidates: Mapping[str, EvaluableParametersLike[TargetT, MetricsT]],
        X: NumericArray,
        y: NDArray[TargetT],
        metric: MetricLike[MetricsT],
        sample_weight: WeightArray | None = None,
        groups: GroupArray | None = None,
    ) -> ModelComparison[MetricsT]:
        """
        Rank model configurations evaluated on identical splits.

        Parameters
        ----------
        candidates : Mapping[str, EvaluableParametersLike[TargetT, MetricsT]]
            The model configurations by name.
        X : NumericArray
            The feature matrix.
        y : NDArray[TargetT]
            The targets.
        metric : MetricLike[MetricsT]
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
        ModelComparison[MetricsT]
            The candidates, best first.

        Raises
        ------
        ValueError
            If there are no candidates, the data is invalid, groups are missing
            or invalid for the splitter, the metric is undefined in any test
            fold of a candidate, which would make its mean incomparable to the
            others, or weights are given and a candidate or the baseline does
            not support them, or a fold has no positive weight where it needs
            one, both detected before any training.
        TypeError
            If groups do not hold integer or string identifiers.
        """
        if not candidates:
            raise ValueError("candidates must not be empty")
        dataset: SupervisedDataset[TargetT] = self._build_dataset(X, y, sample_weight)
        self._validate_weight_support(
            {
                name: parameters.build_processor()
                for name, parameters in candidates.items()
            },
            dataset,
        )
        splits: tuple[DataSplit, ...] = self._split(dataset, groups)
        self._validate_split_weights(dataset, splits)
        evaluated: list[RankedModel[MetricsT]] = [
            self._rank_candidate(name, parameters, dataset, splits, metric)
            for name, parameters in candidates.items()
        ]
        ranking: list[RankedModel[MetricsT]] = sorted(
            evaluated,
            key=lambda entry: entry.score.mean,
            reverse=metric.is_higher_better,
        )
        return ModelComparison(
            metric=metric,
            ranking=tuple(ranking),
            baseline=self._evaluate_baseline(dataset, splits),
        )

    @abstractmethod
    def _build_dataset(
        self,
        X: NumericArray,
        y: NDArray[TargetT],
        sample_weight: WeightArray | None,
    ) -> SupervisedDataset[TargetT]: ...

    def _split(
        self, dataset: SupervisedDataset[TargetT], groups: GroupArray | None
    ) -> tuple[DataSplit, ...]:
        return self.splitter.build_splitter().split(dataset.X, dataset.y, groups)

    def _validate_weight_support(
        self,
        processors: Mapping[str, EvaluableProcessorLike[TargetT, MetricsT]],
        dataset: SupervisedDataset[TargetT],
    ) -> None:
        if dataset.sample_weight is None:
            return
        named: dict[str, EvaluableProcessorLike[TargetT, MetricsT]] = dict(processors)
        if self.is_baseline_evaluated:
            named["baseline"] = self.baseline.build_processor()
        for name, processor in named.items():
            if not processor.is_sample_weight_supported:
                raise ValueError(f"{name!r} does not support sample_weight")

    def _validate_split_weights(
        self, dataset: SupervisedDataset[TargetT], splits: tuple[DataSplit, ...]
    ) -> None:
        weights: WeightArray | None = dataset.sample_weight
        if weights is None:
            return
        for fold_index, split in enumerate(splits):
            if not np.any(weights[split.train_indices] > 0):
                raise ValueError(
                    f"fold {fold_index} cannot be trained on: every sample_weight of its train partition is 0"
                )
            test_weight: WeightArray | None = self._select_evaluation_weight(
                weights[split.test_indices]
            )
            if test_weight is not None and not np.any(test_weight > 0):
                raise ValueError(
                    f"fold {fold_index} cannot be measured: every sample_weight of its test partition is 0; use SampleWeightScope.TRAINING to measure it unweighted"
                )

    @abstractmethod
    def _list_metrics(self) -> tuple[MetricLike[MetricsT], ...]: ...

    def _rank_candidate(
        self,
        name: str,
        parameters: EvaluableParametersLike[TargetT, MetricsT],
        dataset: SupervisedDataset[TargetT],
        splits: tuple[DataSplit, ...],
        metric: MetricLike[MetricsT],
    ) -> RankedModel[MetricsT]:
        evaluation: ModelEvaluation[MetricsT] = self._evaluate_on_splits(
            parameters, dataset, splits
        )
        score: MetricSummary = evaluation.summarize(metric)
        if score.is_partial:
            raise ValueError(
                f"cannot rank by {metric.value}: candidate {name!r} has it in only {score.num_folds} of {score.num_total_folds} test folds"
            )
        return RankedModel(name=name, evaluation=evaluation, score=score)

    def _evaluate_baseline(
        self,
        dataset: SupervisedDataset[TargetT],
        splits: tuple[DataSplit, ...],
    ) -> ModelEvaluation[MetricsT] | None:
        if not self.is_baseline_evaluated:
            return None
        return self._evaluate_on_splits(self.baseline, dataset, splits)

    def _evaluate_on_splits(
        self,
        parameters: EvaluableParametersLike[TargetT, MetricsT],
        dataset: SupervisedDataset[TargetT],
        splits: tuple[DataSplit, ...],
        importance_calculator: PermutationImportanceCalculator[MetricsT] | None = None,
    ) -> ModelEvaluation[MetricsT]:
        folds: tuple[FoldEvaluation[MetricsT], ...] = tuple(
            self._evaluate_fold(
                parameters, dataset, split, fold_index, importance_calculator
            )
            for fold_index, split in enumerate(splits)
        )
        return ModelEvaluation(method=parameters.build_processor().method, folds=folds)

    def _evaluate_fold(
        self,
        parameters: EvaluableParametersLike[TargetT, MetricsT],
        dataset: SupervisedDataset[TargetT],
        split: DataSplit,
        fold_index: int,
        importance_calculator: PermutationImportanceCalculator[MetricsT] | None,
    ) -> FoldEvaluation[MetricsT]:
        train: SupervisedDataset[TargetT] = dataset.subset(split.train_indices)
        test: SupervisedDataset[TargetT] = dataset.subset(split.test_indices)
        processor: EvaluableProcessorLike[TargetT, MetricsT] = (
            parameters.build_processor()
        )
        processor.fit(train.X, train.y, train.sample_weight)
        test_weight: WeightArray | None = self._select_evaluation_weight(
            test.sample_weight
        )
        test_metrics: MetricsT = processor.evaluate(test.X, test.y, test_weight)
        feature_importance: FeatureImportance | None = (
            importance_calculator.compute(processor, test.X, test.y, test_weight)
            if importance_calculator is not None
            and importance_calculator.metric.read_from(test_metrics) is not None
            else None
        )
        return FoldEvaluation(
            fold_index=fold_index,
            train_metrics=processor.evaluate(
                train.X, train.y, self._select_evaluation_weight(train.sample_weight)
            ),
            test_metrics=test_metrics,
            feature_importance=feature_importance,
        )

    def _select_evaluation_weight(
        self, sample_weight: WeightArray | None
    ) -> WeightArray | None:
        match self.sample_weight_scope:
            case SampleWeightScope.TRAINING_AND_EVALUATION:
                return sample_weight
            case SampleWeightScope.TRAINING:
                return None
