# classreg

## Overview

Shared foundation for supervised learning. Layers depend only on those listed before them: shared types, constants and validators, `options/`, `dataset.py`, and the feature importance result; `evaluation/` and `explanation/`, which are generic over the task; and the `classification/` and `regression/` task packages, which do not depend on each other. `explanation/` needs the optional `shap` dependency and is not imported by the other packages.

## Components

| Component | Description |
|-----------|-------------|
| [types.py](./types.py) | Type aliases shared by both tasks. |
| [random_state.py](./random_state.py) | `DEFAULT_RANDOM_STATE`, the default seed of estimators. |
| [parameter_validator.py](./parameter_validator.py) | `ParameterValidator`, runtime checks for NaN and non-integer parameters. |
| [dataset.py](./dataset.py) | `SupervisedDataset`, the abstract validated pair of features and targets. |
| [text_table.py](./text_table.py) | `TextTable`, plain text rendering of results. |
| [feature_importance.py](./feature_importance.py) | `FeatureImportance`, repeated importance observations per feature, ranked and formatted. |
| [options/](./options/README.md) | Enums for estimator options that both tasks share. |
| [evaluation/](./evaluation/README.md) | Cross-validated evaluation, permutation importance, reports, and model comparison. |
| [explanation/](./explanation/README.md) | SHAP values of a fitted model's outputs. |
| [classification/](./classification/README.md) | Classification methods, metrics, and evaluator. |
| [regression/](./regression/README.md) | Regression methods, metrics, and evaluator. |
