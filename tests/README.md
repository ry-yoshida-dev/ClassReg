# Tests

## Overview

Unit tests for the `classreg` package, organized by task package, with tests of the shared components and of how they connect the tasks.

## Components

| Component | Description |
| --- | --- |
| [`test_package.py`](test_package.py) | Tests for the public API layout and shared components across both tasks. |
| [`test_feature_importance.py`](test_feature_importance.py) | Tests for `FeatureImportance`. |
| [`test_monotonic_features.py`](test_monotonic_features.py) | Tests for `MonotonicFeatures` validation and expansion. |
| [`test_sample_weight_validator.py`](test_sample_weight_validator.py) | Tests for `SampleWeightValidator`. |
| [`test_sample_weight_router.py`](test_sample_weight_router.py) | Tests for `SampleWeightRouter`. |
| [`test_config_presets.py`](test_config_presets.py) | Tests that every YAML preset builds its method or evaluator with the default parameters, and of `ClassificationMethodConfig` and `RegressionMethodConfig`. |
| [`tasks/`](tasks/README.md) | Tests for `classreg.tasks`. |
| [`explanation/`](explanation/README.md) | Tests for `classreg.explanation`, skipped without `shap`. |

## Examples

```bash
python -m pytest tests/ -v
```
