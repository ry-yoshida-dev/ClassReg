# methods

## Overview

Parameter classes and enums for each classification method. Every parameter class is frozen, validates its fields on construction, and builds an unfitted processor via `build_processor()`.

## Components

| Component | Description |
|-----------|-------------|
| [baseline/](./baseline/README.md) | Feature-independent reference classifier. |
| [discriminant_analysis/](./discriminant_analysis/README.md) | Discriminant analysis. |
| [ensembles/](./ensembles/README.md) | Ensembles of trees and of other methods. |
| [gaussian_process/](./gaussian_process/README.md) | Gaussian process parameters. |
| [linear/](./linear/README.md) | Linear models. |
| [naive_bayes/](./naive_bayes/README.md) | Naive Bayes classifiers. |
| [neighbors/](./neighbors/README.md) | Neighbor-based methods. |
| [neural_network/](./neural_network/README.md) | Neural networks. |
| [svm/](./svm/README.md) | Support vector machines. |
| [trees/](./trees/README.md) | Single decision trees. |
