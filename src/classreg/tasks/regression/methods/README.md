# methods

## Overview

Parameter classes and enums for each regression method. Every parameter class is frozen, validates its fields on construction, and builds an unfitted processor via `build_processor()`.

## Components

| Component | Description |
|-----------|-------------|
| [baseline/](./baseline/README.md) | Feature-independent reference regressor. |
| [ensembles/](./ensembles/README.md) | Ensembles of trees and of other methods. |
| [gaussian_process/](./gaussian_process/README.md) | Gaussian process parameters and kernels. |
| [generalized_linear/](./generalized_linear/README.md) | Generalized linear models for non-negative targets. |
| [kernel/](./kernel/README.md) | Kernel methods without support vectors. |
| [latent_variable/](./latent_variable/README.md) | Regression through latent variables. |
| [linear/](./linear/README.md) | Linear models. |
| [monotonic/](./monotonic/README.md) | Monotonic regression. |
| [neighbors/](./neighbors/README.md) | Neighbor-based methods. |
| [neural_network/](./neural_network/README.md) | Neural networks. |
| [robust/](./robust/README.md) | Regression robust to outliers or modeling quantiles. |
| [svm/](./svm/README.md) | Support vector machines. |
| [trees/](./trees/README.md) | Single decision trees. |
