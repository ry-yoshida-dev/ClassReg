# hyperparameters

## Overview

Hyperparameter choices that exist identically for classifiers and regressors, one folder per group of related choices, together with the default seed.

## Components

| Component | Description |
|-----------|-------------|
| [random_state.py](./random_state.py) | `DEFAULT_RANDOM_STATE`, the default seed of estimators. |
| [monotonicity/](./monotonicity/README.md) | Features along which predictions may only rise or only fall, for tree models and logistic regression. |
| [neighbors/](./neighbors/README.md) | Options of nearest and radius neighbors. |
| [trees/](./trees/README.md) | Options of tree models and tree ensembles. |
| [multilayer_perceptron/](./multilayer_perceptron/README.md) | Options of multilayer perceptrons. |
| [gaussian_process/](./gaussian_process/README.md) | Options of Gaussian processes. |
| [svm/](./svm/README.md) | Options of support vector machines and kernel ridge. |
