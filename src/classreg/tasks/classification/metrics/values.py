from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import BoolArray, FloatArray
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from ....sample_weight.validator import SampleWeightValidator
from ..types import ClassLabel, CountArray, LabelArray, WeightArray
from .class_score_kind import ClassScoreKind
from .class_scores import ClassScores
from .confusion_matrix import ConfusionMatrix
from .per_class import PerClassMetrics


@dataclass(frozen=True)
class ClassificationMetricValues:
    """
    Performance of a classifier on one set of labeled samples.

    Macro averages run over the classes that occur in the true or predicted
    labels, so a class absent from both does not distort them.

    With sample weights, samples of weight 0 are left out and the other samples
    count in proportion to their weight, in every metric except the confusion
    matrix and the per-class support, which stay counts of samples.

    Attributes
    ----------
    num_samples : int
        Number of evaluated samples, those with a positive weight.
    accuracy : float
        Fraction of correct predictions.
    balanced_accuracy : float
        Mean recall over the classes present in the true labels.
    macro_precision : float
        Unweighted mean precision.
    macro_recall : float
        Unweighted mean recall.
    macro_f1 : float
        Unweighted mean F1.
    weighted_f1 : float
        Mean F1 weighted by the total sample weight of each true class.
    matthews_correlation : float | None
        Matthews correlation coefficient; None for a single sample or when only
        one class occurs.
    cohen_kappa : float | None
        Cohen's kappa; None for a single sample or when only one class occurs.
    roc_auc : float | None
        Macro one-vs-rest ROC AUC over the classes where it is defined, also for
        binary problems; the positive class's value is in ``per_class``.
    average_precision : float | None
        Macro one-vs-rest average precision over the classes where it is defined;
        None for a single sample, where any score would yield a perfect value.
    log_loss : float | None
        Cross-entropy loss; None unless the scores are probabilities.
    per_class : tuple[PerClassMetrics, ...]
        Metrics of each class known to the classifier.
    confusion_matrix : ConfusionMatrix
        Counts of true against predicted classes.
    """

    num_samples: int
    accuracy: float
    balanced_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    matthews_correlation: float | None
    cohen_kappa: float | None
    roc_auc: float | None
    average_precision: float | None
    log_loss: float | None
    per_class: tuple[PerClassMetrics, ...]
    confusion_matrix: ConfusionMatrix

    @classmethod
    def compute(
        cls,
        y_true: LabelArray,
        y_pred: LabelArray,
        scores: ClassScores,
        sample_weight: WeightArray | None = None,
    ) -> ClassificationMetricValues:
        """
        Compute all metrics from labels and per-class scores.

        Parameters
        ----------
        y_true : LabelArray
            The true labels with shape (n_samples,).
        y_pred : LabelArray
            The predicted labels with shape (n_samples,).
        scores : ClassScores
            The per-class scores with shape (n_samples, n_classes).
        sample_weight : WeightArray | None
            Non-negative weights with shape (n_samples,), at least one of them
            positive; None to weight all samples equally.

        Returns
        -------
        ClassificationMetricValues
            The computed metrics.

        Raises
        ------
        TypeError
            If the weights are not numeric.
        ValueError
            If the inputs are empty or misaligned, if a label is not one of
            the scored classes, or if a weight is negative or not finite or
            none is positive.
        """
        cls._validate_inputs(y_true, y_pred, scores, sample_weight)
        weights: WeightArray | None = None
        if sample_weight is not None:
            is_evaluated: BoolArray = sample_weight > 0
            y_true = y_true[is_evaluated]
            y_pred = y_pred[is_evaluated]
            scores = ClassScores(
                classes=scores.classes,
                values=scores.values[is_evaluated],
                kind=scores.kind,
            )
            weights = sample_weight[is_evaluated]
        matrix: ConfusionMatrix = ConfusionMatrix.from_predictions(
            y_true, y_pred, scores.classes
        )
        support: CountArray = matrix.counts.sum(axis=1)
        predicted: CountArray = matrix.counts.sum(axis=0)
        precision: FloatArray
        recall: FloatArray
        f1: FloatArray
        class_weight: NDArray[np.integer | np.floating]
        precision, recall, f1, class_weight = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=scores.classes,
            average=None,
            zero_division=0,
            sample_weight=weights,
        )
        per_class: tuple[PerClassMetrics, ...] = cls._build_per_class(
            y_true, scores, weights, precision, recall, f1, support
        )
        is_class_active: BoolArray = (support > 0) | (predicted > 0)
        return cls(
            num_samples=y_true.size,
            accuracy=float(accuracy_score(y_true, y_pred, sample_weight=weights)),
            balanced_accuracy=float(np.mean(recall[support > 0])),
            macro_precision=cls._mean_over_active(precision, is_class_active),
            macro_recall=cls._mean_over_active(recall, is_class_active),
            macro_f1=cls._mean_over_active(f1, is_class_active),
            weighted_f1=float(np.average(f1, weights=class_weight)),
            matthews_correlation=cls._compute_matthews_correlation(
                y_true, y_pred, weights
            ),
            cohen_kappa=cls._compute_cohen_kappa(y_true, y_pred, weights),
            roc_auc=cls._mean_of_defined([item.roc_auc for item in per_class]),
            average_precision=cls._mean_of_defined(
                [item.average_precision for item in per_class]
            ),
            log_loss=cls._compute_log_loss(y_true, scores, weights),
            per_class=per_class,
            confusion_matrix=matrix,
        )

    @staticmethod
    def _validate_inputs(
        y_true: LabelArray,
        y_pred: LabelArray,
        scores: ClassScores,
        sample_weight: WeightArray | None,
    ) -> None:
        if y_true.ndim != 1 or y_true.size == 0:
            raise ValueError(f"y_true must be non-empty and 1-D, got {y_true.shape}")
        if y_pred.shape != y_true.shape:
            raise ValueError(
                f"y_pred must have shape {y_true.shape}, got {y_pred.shape}"
            )
        if scores.values.shape[0] != y_true.size:
            raise ValueError(
                f"scores must have {y_true.size} rows, got {scores.values.shape[0]}"
            )
        for name, labels in (("y_true", y_true), ("y_pred", y_pred)):
            unknown: LabelArray = np.setdiff1d(labels, scores.classes)
            if unknown.size > 0:
                raise ValueError(
                    f"{name} contains labels the classifier was not fitted on: {unknown.tolist()}"
                )
        if sample_weight is not None:
            SampleWeightValidator.validate(sample_weight, y_true.shape)
            SampleWeightValidator.require_positive(sample_weight)

    @staticmethod
    def _build_per_class(
        y_true: LabelArray,
        scores: ClassScores,
        weights: WeightArray | None,
        precision: FloatArray,
        recall: FloatArray,
        f1: FloatArray,
        support: CountArray,
    ) -> tuple[PerClassMetrics, ...]:
        labels: list[ClassLabel] = cast(list[ClassLabel], scores.classes.tolist())
        precisions: list[float] = cast(list[float], precision.tolist())
        recalls: list[float] = cast(list[float], recall.tolist())
        f1_scores: list[float] = cast(list[float], f1.tolist())
        supports: list[int] = cast(list[int], support.tolist())
        return tuple(
            PerClassMetrics(
                label=label,
                precision=precisions[position],
                recall=recalls[position],
                f1=f1_scores[position],
                support=supports[position],
                roc_auc=ClassificationMetricValues._compute_roc_auc(
                    np.equal(y_true, label), scores.values[:, position], weights
                ),
                average_precision=ClassificationMetricValues._compute_average_precision(
                    np.equal(y_true, label), scores.values[:, position], weights
                ),
            )
            for position, label in enumerate(labels)
        )

    @staticmethod
    def _compute_roc_auc(
        is_positive: BoolArray, scores: FloatArray, weights: WeightArray | None
    ) -> float | None:
        num_positive: int = int(np.count_nonzero(is_positive))
        if num_positive == 0 or num_positive == is_positive.size:
            return None
        return float(roc_auc_score(is_positive, scores, sample_weight=weights))

    @staticmethod
    def _compute_average_precision(
        is_positive: BoolArray, scores: FloatArray, weights: WeightArray | None
    ) -> float | None:
        if is_positive.size < 2 or not np.any(is_positive):
            return None
        return float(
            average_precision_score(is_positive, scores, sample_weight=weights)
        )

    @staticmethod
    def _compute_matthews_correlation(
        y_true: LabelArray, y_pred: LabelArray, weights: WeightArray | None
    ) -> float | None:
        if y_true.size < 2 or np.union1d(y_true, y_pred).size < 2:
            return None
        return float(matthews_corrcoef(y_true, y_pred, sample_weight=weights))

    @staticmethod
    def _compute_cohen_kappa(
        y_true: LabelArray, y_pred: LabelArray, weights: WeightArray | None
    ) -> float | None:
        if y_true.size < 2 or np.union1d(y_true, y_pred).size < 2:
            return None
        return float(cohen_kappa_score(y_true, y_pred, sample_weight=weights))

    @staticmethod
    def _compute_log_loss(
        y_true: LabelArray, scores: ClassScores, weights: WeightArray | None
    ) -> float | None:
        match scores.kind:
            case ClassScoreKind.PROBABILITY:
                return float(
                    log_loss(
                        y_true,
                        scores.values,
                        labels=scores.classes,
                        sample_weight=weights,
                    )
                )
            case ClassScoreKind.MARGIN:
                return None

    @staticmethod
    def _mean_over_active(values: FloatArray, is_class_active: BoolArray) -> float:
        return float(np.mean(values[is_class_active]))

    @staticmethod
    def _mean_of_defined(values: list[float | None]) -> float | None:
        defined: list[float] = [value for value in values if value is not None]
        return float(np.mean(defined)) if defined else None
