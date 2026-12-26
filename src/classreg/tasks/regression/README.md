# regression

## Overview

Regression on top of the shared foundation. `methods/` holds parameter classes that build processors, `metrics/` computes performance from true and predicted values, and `RegressionEvaluator` adds k-fold defaults to the shared evaluator.

## Components

| Component | Description |
|-----------|-------------|
| [types.py](./types.py) | Type aliases for targets. |
| [method.py](./method.py) | `RegressionMethod` enum of available methods. |
| [dataset.py](./dataset.py) | `RegressionDataset`, the validated pair of features and targets. |
| [parameter.py](./parameter.py) | Abstract base class for regression parameters, registering each method's parameter type. |
| [method_config.py](./method_config.py) | `RegressionMethodConfig`, a method and its parameters as written in a config section. |
| [processor.py](./processor.py) | `RegressionProcessor`, with validation, fitted state, `predict`, `evaluate`, and the predictions explanations attribute. |
| [protocol.py](./protocol.py) | `RegressorLike`, the structural type of wrapped estimators. |
| [evaluator.py](./evaluator.py) | `RegressionEvaluator`, with k-fold splits and a mean baseline by default. |
| [methods/](./methods/README.md) | Per-method parameter classes and enums. |
| [metrics/](./metrics/README.md) | Performance metrics computed from true and predicted values. |
