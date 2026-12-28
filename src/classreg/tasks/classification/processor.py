from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import cast

import numpy as np
from array_type import FloatArray, NumericArray
from sklearn.exceptions import NotFittedError

from ...hyperparameters.monotonicity import MonotonicFeaturesBinder
from ...sample_weight.router import SampleWeightRouter
from .dataset import ClassificationDataset
from .method import ClassificationMethod
from .metrics import ClassificationMetricValues, ClassScoreKind, ClassScores
from .types import LabelArray, WeightArray


@dataclass(eq=False)
class ClassificationProcessor(ABC):
    """
    Unified interface over a fitted-on-demand classifier.

    Subclasses provide the estimator calls; this base class validates the data
    and tracks the classes of the last successful fit. The type of per-class
    scores differs by subclass: see ProbabilisticClassificationProcessor and
    MarginClassificationProcessor.

    Attributes
    ----------
    method : ClassificationMethod
        The classification method this processor implements.
    """

    method: ClassificationMethod
    _fitted_classes: LabelArray | None = field(default=None, init=False, repr=False)
    _monotonic_binder: MonotonicFeaturesBinder | None = field(
        default=None, init=False, repr=False
    )

    def fit(
        self,
        X: NumericArray,
        y: LabelArray,
        sample_weight: WeightArray | None = None,
    ) -> None:
        """
        Fit the classifier.

        Parameters
        ----------
        X : NumericArray
            The feature matrix with shape (n_samples, n_features).
        y : LabelArray
            The class labels with shape (n_samples,).
        sample_weight : WeightArray | None
            Non-negative per-sample weights with shape (n_samples,); None to
            weight all samples equally. Feature scaling uses them when it can:
            standardization does, while scaling by ranges or quantiles does not.

        Raises
        ------
        TypeError
            If the features are not numeric, the labels are not discrete, or
            the weights are not numeric.
        ValueError
            If the shapes are invalid, y contains fewer than two classes among
            the samples of positive weight, the weights are invalid, or the
            method does not support weights.
        """
        self._fitted_classes = None
        dataset: ClassificationDataset = ClassificationDataset(
            X=X, y=y, sample_weight=sample_weight
        )
        classes: LabelArray = dataset.classes
        weighted_classes: LabelArray = (
            classes
            if dataset.sample_weight is None
            else np.unique(dataset.y[dataset.sample_weight > 0])
        )
        if weighted_classes.size < 2:
            raise ValueError(
                f"y must contain at least 2 classes, got {weighted_classes.size}"
            )
        if self._monotonic_binder is None:
            self._monotonic_binder = MonotonicFeaturesBinder.find(
                self.underlying_estimator
            )
        n_features: int = cast(tuple[int, int], dataset.X.shape)[1]
        self._monotonic_binder.apply(self.underlying_estimator, n_features)
        SampleWeightRouter.fit(
            self.underlying_estimator, dataset.X, dataset.y, dataset.sample_weight
        )
        classes.setflags(write=False)
        self._fitted_classes = classes

    @property
    @abstractmethod
    def underlying_estimator(self) -> object:
        """
        Get the wrapped estimator, for building ensembles from it.

        Returns
        -------
        object
            The underlying estimator.
        """

    @property
    def is_sample_weight_supported(self) -> bool:
        """
        Check whether fit accepts per-sample weights.

        Returns
        -------
        bool
            True if the method can be trained with weights.
        """
        return SampleWeightRouter.is_supported(self.underlying_estimator)

    @property
    @abstractmethod
    def score_kind(self) -> ClassScoreKind:
        """
        Get the meaning of the per-class scores of this processor.

        Returns
        -------
        ClassScoreKind
            The kind of the scores.
        """

    @property
    def classes(self) -> LabelArray:
        """
        Get the sorted class labels seen during the last fit.

        Returns
        -------
        LabelArray
            The read-only sorted class labels.

        Raises
        ------
        NotFittedError
            If fit has not completed successfully yet.
        """
        if self._fitted_classes is None:
            raise NotFittedError("Processor is not fitted yet. Call fit() first.")
        return self._fitted_classes

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Get the names of the columns of compute_outputs.

        Returns
        -------
        tuple[str, ...]
            The class labels as strings, in sorted order.

        Raises
        ------
        NotFittedError
            If fit has not completed successfully yet.
        """
        names: list[str] = cast(list[str], self.classes.astype(np.str_).tolist())
        return tuple(names)

    def compute_outputs(self, X: NumericArray) -> FloatArray:
        """
        Compute the model outputs that explanations attribute to features.

        Parameters
        ----------
        X : NumericArray
            The feature matrix.

        Returns
        -------
        FloatArray
            The per-class scores, of the kind given by score_kind, with shape
            (n_samples, n_classes).

        Raises
        ------
        NotFittedError
            If fit has not completed successfully yet.
        """
        _ = self.classes
        return self._compute_class_scores(X).values

    def predict(self, X: NumericArray) -> LabelArray:
        """
        Predict class labels.

        Parameters
        ----------
        X : NumericArray
            The feature matrix.

        Returns
        -------
        LabelArray
            The predicted labels with shape (n_samples,).

        Raises
        ------
        NotFittedError
            If fit has not completed successfully yet.
        """
        _ = self.classes
        return self._predict_labels(X)

    def evaluate(
        self,
        X: NumericArray,
        y: LabelArray,
        sample_weight: WeightArray | None = None,
    ) -> ClassificationMetricValues:
        """
        Measure the performance of the fitted classifier on labeled data.

        Parameters
        ----------
        X : NumericArray
            The feature matrix.
        y : LabelArray
            The true class labels.
        sample_weight : WeightArray | None
            Non-negative per-sample weights of the metrics; None to weight all
            samples equally. Works for every method, whether or not it was
            trained with weights.

        Returns
        -------
        ClassificationMetricValues
            The performance metrics.

        Raises
        ------
        NotFittedError
            If fit has not completed successfully yet.
        TypeError
            If the features are not numeric, the labels are not discrete, or
            the weights are not numeric.
        ValueError
            If the shapes are invalid, y contains labels unseen during fit, or
            the weights are invalid.
        """
        dataset: ClassificationDataset = ClassificationDataset(
            X=X, y=y, sample_weight=sample_weight
        )
        return ClassificationMetricValues.compute(
            y_true=dataset.y,
            y_pred=self.predict(dataset.X),
            scores=self._compute_class_scores(dataset.X),
            sample_weight=dataset.sample_weight,
        )

    @abstractmethod
    def _predict_labels(self, X: NumericArray) -> LabelArray: ...

    @abstractmethod
    def _compute_class_scores(self, X: NumericArray) -> ClassScores: ...
