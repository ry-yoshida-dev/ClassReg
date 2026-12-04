# Tests

## Overview

Unit tests for the `classreg` package, organized by task package, with tests of the shared components and of how they connect the tasks.

## Components

| Component | Description |
| --- | --- |
| [`test_package.py`](test_package.py) | Tests for the public API layout and shared components across both tasks. |
| [`test_feature_importance.py`](test_feature_importance.py) | Tests for `FeatureImportance`. |
| [`test_monotonic_constraint.py`](test_monotonic_constraint.py) | Tests for `MonotonicConstraint` conversion and validation. |
| [`classification/`](classification/README.md) | Tests for `classreg.classification`. |
| [`regression/`](regression/README.md) | Tests for `classreg.regression`. |
| [`explanation/`](explanation/README.md) | Tests for `classreg.explanation`, skipped without `shap`. |

## Examples

```bash
python -m pytest tests/ -v
```
