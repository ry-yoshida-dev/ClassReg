# estimators

## Overview

scikit-learn compatible classifiers that `classreg` implements itself, for options scikit-learn's own estimators do not offer. Parameter classes in `methods/` build them like any scikit-learn estimator.

## Components

| Component | Description |
|-----------|-------------|
| [sign_constrained_logistic_regression.py](./sign_constrained_logistic_regression.py) | `SignConstrainedLogisticRegression`, binary L2 logistic regression whose coefficients keep given signs. |
| [linear_fit.py](./linear_fit.py) | `LinearFit`, the fitted state of a binary linear classifier. |
