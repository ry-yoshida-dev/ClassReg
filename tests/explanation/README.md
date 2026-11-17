# explanation

## Overview

Unit tests for the `classreg.explanation` package. They are skipped when the optional `shap` dependency is not installed.

## Components

| File | Description |
| --- | --- |
| [`conftest.py`](conftest.py) | Skips collection without `shap`. |
| [`test_shap_explainer.py`](test_shap_explainer.py) | Tests for `ShapExplainer` on regressors and classifiers. |
| [`test_shap_values.py`](test_shap_values.py) | Tests for `ShapValues` validation, output selection, and conversion. |
