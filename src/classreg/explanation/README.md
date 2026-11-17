# explanation

## Overview

Task-independent SHAP explanations of a fitted processor's outputs: the prediction of a regressor, or the score of each class of a classifier. Requires the optional `shap` dependency.

## Components

| Component | Description |
|-----------|-------------|
| [protocol.py](./protocol.py) | `ExplainableProcessorLike`, the structural type of processors with named outputs. |
| [explainer.py](./explainer.py) | `ShapExplainer`, model-agnostic SHAP values against a background sample. |
| [shap_values.py](./shap_values.py) | `ShapValues`, the values per sample, feature, and output, with global importance and conversion for `shap.plots`. |
