from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shap
from array_type import FloatArray

from ..feature_importance import FeatureImportance


@dataclass(frozen=True, eq=False)
class ShapValues:
    """
    SHAP values of each explained sample, feature, and model output.

    For each sample and output, the base value plus the sum of the values over
    the features equals the model output.

    Attributes
    ----------
    values : FloatArray
        The read-only values with shape (n_samples, n_features, n_outputs).
    base_values : FloatArray
        The read-only expected outputs over the background samples, with shape
        (n_samples, n_outputs).
    data : FloatArray
        The read-only explained samples with shape (n_samples, n_features).
    feature_names : tuple[str, ...]
        The unique feature names.
    output_names : tuple[str, ...]
        The unique output names: ``prediction`` for regression, and the class
        labels as strings for classification.

    Raises
    ------
    ValueError
        If the shapes are inconsistent or the names are not unique.
    """

    values: FloatArray
    base_values: FloatArray
    data: FloatArray
    feature_names: tuple[str, ...]
    output_names: tuple[str, ...]

    def __post_init__(self) -> None:
        values: FloatArray = np.array(self.values, dtype=np.float64)
        base_values: FloatArray = np.array(self.base_values, dtype=np.float64)
        data: FloatArray = np.array(self.data, dtype=np.float64)
        num_features: int = len(self.feature_names)
        num_outputs: int = len(self.output_names)
        if len(set(self.feature_names)) != num_features:
            raise ValueError("feature_names must be unique")
        if len(set(self.output_names)) != num_outputs:
            raise ValueError("output_names must be unique")
        if values.ndim != 3 or values.shape[1:] != (num_features, num_outputs):
            raise ValueError(
                f"values must have shape (n_samples, {num_features}, {num_outputs}), got {values.shape}"
            )
        num_samples: int = len(values)
        if base_values.shape != (num_samples, num_outputs):
            raise ValueError(
                f"base_values must have shape ({num_samples}, {num_outputs}), got {base_values.shape}"
            )
        if data.shape != (num_samples, num_features):
            raise ValueError(
                f"data must have shape ({num_samples}, {num_features}), got {data.shape}"
            )
        for array in (values, base_values, data):
            array.setflags(write=False)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "base_values", base_values)
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "feature_names", tuple(self.feature_names))
        object.__setattr__(self, "output_names", tuple(self.output_names))

    def get_output_values(self, output: str | None = None) -> FloatArray:
        """
        Get the SHAP values of one output.

        Parameters
        ----------
        output : str | None
            The output name, such as a class label as a string; None when there
            is only one output.

        Returns
        -------
        FloatArray
            The values with shape (n_samples, n_features).

        Raises
        ------
        ValueError
            If output is None with several outputs.
        KeyError
            If the output is unknown.
        """
        return self.values[:, :, self._find_output(output)]

    def compute_feature_importance(
        self, output: str | None = None
    ) -> FeatureImportance:
        """
        Measure global feature importance as the mean absolute SHAP value.

        Parameters
        ----------
        output : str | None
            The output name; None when there is only one output.

        Returns
        -------
        FeatureImportance
            One observation per explained sample: the absolute SHAP value.

        Raises
        ------
        ValueError
            If output is None with several outputs.
        KeyError
            If the output is unknown.
        """
        position: int = self._find_output(output)
        return FeatureImportance(
            measure=f"mean |SHAP| ({self.output_names[position]})",
            feature_names=self.feature_names,
            observations=np.abs(self.values[:, :, position]).T,
        )

    def to_explanation(self, output: str | None = None) -> shap.Explanation:
        """
        Convert one output to a shap Explanation, for use with ``shap.plots``.

        Parameters
        ----------
        output : str | None
            The output name; None when there is only one output.

        Returns
        -------
        shap.Explanation
            The explanation of that output for every sample.

        Raises
        ------
        ValueError
            If output is None with several outputs.
        KeyError
            If the output is unknown.
        """
        position: int = self._find_output(output)
        return shap.Explanation(
            values=np.array(self.values[:, :, position]),
            base_values=np.array(self.base_values[:, position]),
            data=np.array(self.data),
            feature_names=list(self.feature_names),
        )

    def _find_output(self, output: str | None) -> int:
        if output is None:
            if len(self.output_names) != 1:
                raise ValueError(
                    f"output must name one of {self.output_names} when there are several outputs"
                )
            return 0
        if output not in self.output_names:
            raise KeyError(output)
        return self.output_names.index(output)
