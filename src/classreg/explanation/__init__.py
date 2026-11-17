"""SHAP explanations; requires the ``shap`` extra (``pip install classreg[shap]``)."""

from .explainer import ShapExplainer
from .protocol import ExplainableProcessorLike
from .shap_values import ShapValues

__all__ = [
    "ExplainableProcessorLike",
    "ShapExplainer",
    "ShapValues",
]
