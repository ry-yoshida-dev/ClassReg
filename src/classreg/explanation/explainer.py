from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import shap
from array_type import FloatArray, IndexArray, NumericArray

from ..feature_importance import FeatureImportance
from ..hyperparameters.random_state import DEFAULT_RANDOM_STATE
from ..hyperparameters.validator import ParameterValidator
from .protocol import ExplainableProcessorLike
from .shap_values import ShapValues


@dataclass(frozen=True)
class ShapExplainer:
    """
    Model-agnostic SHAP values of a fitted processor's outputs.

    Features hidden from the model are replaced by background samples,
    independently of the other features. With up to 10 features the values are
    exact; with more, they are estimated from feature permutations. The cost
    grows with the number of explained samples, the number of features, and
    the background size, so explain a subset when the data is large.

    Attributes
    ----------
    background_size : int
        Maximum number of background samples; larger backgrounds are randomly
        subsampled to this size.
    feature_names : tuple[str, ...] | None
        Names of the feature columns; None to name them ``x0``, ``x1``, ...
    random_state : int | None
        Seed for subsampling the background and for the permutations.

    Raises
    ------
    TypeError
        If an integer parameter is not an integer.
    ValueError
        If background_size is not positive.
    """

    background_size: int = 100
    feature_names: tuple[str, ...] | None = None
    random_state: int | None = DEFAULT_RANDOM_STATE

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(
            background_size=self.background_size, random_state=self.random_state
        )
        if self.background_size <= 0:
            raise ValueError("background_size must be greater than 0")
        if self.feature_names is not None:
            object.__setattr__(self, "feature_names", tuple(self.feature_names))

    def explain(
        self,
        processor: ExplainableProcessorLike,
        X: NumericArray,
        background: NumericArray,
    ) -> ShapValues:
        """
        Attribute the processor's outputs on each sample to the features.

        Parameters
        ----------
        processor : ExplainableProcessorLike
            The fitted processor.
        X : NumericArray
            The samples to explain, with shape (n_samples, n_features).
        background : NumericArray
            Representative samples, typically the training data, with shape
            (n_background_samples, n_features); the base values are the mean
            outputs over them.

        Returns
        -------
        ShapValues
            The values of every sample, feature, and output.

        Raises
        ------
        ValueError
            If X or background is not a non-empty matrix, their numbers of
            features differ, or the feature names do not match them.
        NotFittedError
            If the processor is not fitted.
        """
        samples: FloatArray = self._to_matrix(X, "X")
        reference: FloatArray = self._to_matrix(background, "background")
        num_features: int = cast(tuple[int, int], samples.shape)[1]
        num_background_samples: int
        num_background_features: int
        num_background_samples, num_background_features = cast(
            tuple[int, int], reference.shape
        )
        if num_background_features != num_features:
            raise ValueError(
                f"background must have {num_features} features like X, got {num_background_features}"
            )
        feature_names: tuple[str, ...] = FeatureImportance.build_feature_names(
            self.feature_names, num_features
        )
        output_names: tuple[str, ...] = processor.output_names
        rng: np.random.Generator = np.random.default_rng(self.random_state)
        if num_background_samples > self.background_size:
            chosen: IndexArray = rng.choice(
                num_background_samples, size=self.background_size, replace=False
            )
            reference = reference[chosen]
        explainer: shap.Explainer = shap.Explainer(
            processor.compute_outputs,
            shap.maskers.Independent(reference, max_samples=len(reference)),
            seed=None if self.random_state is None else int(rng.integers(2**31)),
        )
        explanation: shap.Explanation = explainer(
            samples, max_evals="auto", silent=True
        )
        num_samples: int = len(samples)
        num_outputs: int = len(output_names)
        # shap drops the output axis when there is a single output.
        return ShapValues(
            values=explanation.values.reshape(num_samples, num_features, num_outputs),
            base_values=explanation.base_values.reshape(num_samples, num_outputs),
            data=samples,
            feature_names=feature_names,
            output_names=output_names,
        )

    @staticmethod
    def _to_matrix(array: NumericArray, name: str) -> FloatArray:
        matrix: FloatArray = np.asarray(array, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ValueError(
                f"{name} must be a non-empty 2-D matrix, got {matrix.shape}"
            )
        return matrix
