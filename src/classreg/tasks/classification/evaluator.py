from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import reduce
from typing import override

from array_type import NumericArray
from data_splitter import GroupArray, SplitterConfig, SplitterMethod

from ...evaluation import (
    EvaluableParametersLike,
    EvaluableProcessorLike,
    EvaluationReport,
    MetricLike,
    ModelComparison,
    ModelEvaluation,
    PermutationImportanceCalculator,
    SupervisedEvaluator,
)
from .dataset import ClassificationDataset
from .method import ClassificationMethod
from .method_config import ClassificationMethodConfig
from .metrics import (
    ClassificationMetric,
    ClassificationMetricValues,
    ClassScoreKind,
    ConfusionMatrix,
)
from .processor import ClassificationProcessor
from .types import LabelArray, LabelScalar, WeightArray


@dataclass(frozen=True)
class ClassificationEvaluator(
    SupervisedEvaluator[LabelScalar, ClassificationMetricValues]
):
    """
    Evaluator with stratified folds and a class prior baseline by default.

    Evaluation raises ValueError if a split trains on fewer than two classes or
    tests on a class missing from its training samples.

    With leave-one-out splits and balanced classes, the class prior baseline
    scores close to zero, because leaving a sample out makes another class the
    majority, so improvements over it are overstated.

    Attributes
    ----------
    splitter : SplitterConfig
        The strategy that partitions the dataset.
    baseline : ClassificationMethodConfig
        The reference model evaluated on the same splits.
    is_baseline_evaluated : bool
        Whether the baseline is evaluated; False to skip it.
    sample_weight_scope : SampleWeightScope
        Where per-sample weights apply, when they are given.
    """

    splitter: SplitterConfig = field(
        default_factory=lambda: SplitterConfig(SplitterMethod.STRATIFIED_K_FOLD)
    )
    baseline: ClassificationMethodConfig = field(
        default_factory=lambda: ClassificationMethodConfig(
            ClassificationMethod.BASELINE
        )
    )

    @staticmethod
    def combine_confusion_matrices(
        evaluation: ModelEvaluation[ClassificationMetricValues],
    ) -> ConfusionMatrix:
        """
        Sum the confusion matrices of all test partitions of an evaluation.

        With repeated splitters, a sample is counted once per time it is tested.

        Parameters
        ----------
        evaluation : ModelEvaluation[ClassificationMetricValues]
            The cross-validated evaluation.

        Returns
        -------
        ConfusionMatrix
            The combined confusion matrix.
        """
        return reduce(
            ConfusionMatrix.combine,
            [fold.test_metrics.confusion_matrix for fold in evaluation.folds],
        )

    @override
    def evaluate(
        self,
        parameters: EvaluableParametersLike[LabelScalar, ClassificationMetricValues],
        X: NumericArray,
        y: LabelArray,
        importance_calculator: PermutationImportanceCalculator[
            ClassificationMetricValues
        ]
        | None = None,
        sample_weight: WeightArray | None = None,
        groups: GroupArray | None = None,
    ) -> EvaluationReport[ClassificationMetricValues]:
        """
        Evaluate one model configuration.

        Parameters
        ----------
        parameters : EvaluableParametersLike[LabelScalar, ClassificationMetricValues]
            The model configuration.
        X : NumericArray
            The feature matrix.
        y : LabelArray
            The class labels.
        importance_calculator : PermutationImportanceCalculator[ClassificationMetricValues] | None
            The permutation importance to measure on each test partition, with
            the model fitted on that fold; None to skip it. Folds where its
            metric is undefined are left out, so the report has no importance
            when it is undefined in all of them.
        sample_weight : WeightArray | None
            Non-negative per-sample weights, applied as sample_weight_scope
            says; None to weight all samples equally.
        groups : GroupArray | None
            The group identifier of each sample, with shape (n_samples,);
            required by splitters that keep groups together or fix the test
            folds in advance, and ignored by the others.

        Returns
        -------
        EvaluationReport[ClassificationMetricValues]
            The per-fold results and the baseline.

        Raises
        ------
        ValueError
            If the model's kind of scores cannot define the importance metric,
            which is detected before any training, or for the reasons of the
            base method.
        """
        if importance_calculator is not None:
            self._validate_candidates(
                {parameters.build_processor().method.value: parameters},
                importance_calculator.metric,
            )
        return super().evaluate(
            parameters, X, y, importance_calculator, sample_weight, groups
        )

    @override
    def compare(
        self,
        candidates: Mapping[
            str, EvaluableParametersLike[LabelScalar, ClassificationMetricValues]
        ],
        X: NumericArray,
        y: LabelArray,
        metric: MetricLike[ClassificationMetricValues] = ClassificationMetric.MACRO_F1,
        sample_weight: WeightArray | None = None,
        groups: GroupArray | None = None,
    ) -> ModelComparison[ClassificationMetricValues]:
        """
        Rank model configurations evaluated on identical splits.

        Parameters
        ----------
        candidates : Mapping[str, EvaluableParametersLike[LabelScalar, ClassificationMetricValues]]
            The model configurations by name.
        X : NumericArray
            The feature matrix.
        y : LabelArray
            The class labels.
        metric : MetricLike[ClassificationMetricValues]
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
        ModelComparison[ClassificationMetricValues]
            The candidates, best first.

        Raises
        ------
        ValueError
            If a candidate's kind of scores cannot define the metric, which is
            detected before any training, or for the reasons of the base method.
        """
        self._validate_candidates(candidates, metric)
        return super().compare(candidates, X, y, metric, sample_weight, groups)

    @staticmethod
    def _validate_candidates(
        candidates: Mapping[
            str, EvaluableParametersLike[LabelScalar, ClassificationMetricValues]
        ],
        metric: MetricLike[ClassificationMetricValues],
    ) -> None:
        if not isinstance(metric, ClassificationMetric):
            return
        for name, parameters in candidates.items():
            processor: EvaluableProcessorLike[
                LabelScalar, ClassificationMetricValues
            ] = parameters.build_processor()
            if not isinstance(processor, ClassificationProcessor):
                continue
            kind: ClassScoreKind = processor.score_kind
            if not metric.is_defined_for(kind):
                raise ValueError(
                    f"{metric.value} is undefined for {name!r}, which produces {kind.value} scores"
                )

    @override
    def _build_dataset(
        self, X: NumericArray, y: LabelArray, sample_weight: WeightArray | None
    ) -> ClassificationDataset:
        return ClassificationDataset(X=X, y=y, sample_weight=sample_weight)

    @override
    def _list_metrics(self) -> tuple[MetricLike[ClassificationMetricValues], ...]:
        return tuple(ClassificationMetric)
