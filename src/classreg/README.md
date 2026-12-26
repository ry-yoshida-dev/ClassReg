# classreg

## Overview

Shared foundation for supervised learning. Layers depend only on those listed before them: the shared types, the dataset and the feature importance result, with `formatting/`, `hyperparameters/` and `sample_weight/`; `evaluation/` and `explanation/`, which are generic over the task; and the task packages in `tasks/`. `explanation/` needs the optional `shap` dependency and is not imported by the other packages.

## Components

| Component | Description |
|-----------|-------------|
| [types.py](./types.py) | Type aliases shared by both tasks. |
| [dataset.py](./dataset.py) | `SupervisedDataset`, the abstract validated pair of features and targets. |
| [feature_importance.py](./feature_importance.py) | `FeatureImportance`, repeated importance observations per feature, ranked and formatted. |
| [formatting/](./formatting/README.md) | Plain text rendering of results. |
| [hyperparameters/](./hyperparameters/README.md) | Hyperparameter choices shared by both tasks, their validation, and the default seed. |
| [sample_weight/](./sample_weight/README.md) | Validation of per-sample weights and their routing into estimator pipelines. |
| [evaluation/](./evaluation/README.md) | Cross-validated evaluation, permutation importance, reports, and model comparison. |
| [explanation/](./explanation/README.md) | SHAP values of a fitted model's outputs. |
| [tasks/](./tasks/README.md) | Classification and regression methods, metrics, and evaluators. |
| [config/](./config/README.md) | YAML presets of every method and evaluator, mirroring the code of each task. |
