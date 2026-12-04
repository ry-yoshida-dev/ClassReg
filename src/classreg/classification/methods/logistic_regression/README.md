# logistic_regression

## Overview

Parameters for scikit-learn `LogisticRegression`. The default pipeline standardizes features. Monotonic constraints switch the estimator to [`SignConstrainedLogisticRegression`](../../estimators/README.md).

## Components

| Component | Description |
|-----------|-------------|
| [parameter.py](./parameter.py) | `LogisticRegressionParameters`, which also validates solver and penalty compatibility. |
| [solver.py](./solver.py) | `LogisticRegressionSolver` enum. |
