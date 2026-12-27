# regression

## Overview

Unit tests for the `classreg.tasks.regression` package: data validation, metrics checked by hand and against scikit-learn, parameter validation and forwarding, monotonic constraints, processor behavior for all methods, and end-to-end evaluation with DataSplitter strategies, whose partitions DataSplitter tests itself.

## Components

| File | Description |
| --- | --- |
| [`helpers.py`](helpers.py) | Shared synthetic datasets. |
| [`test_dataset.py`](test_dataset.py) | Tests for `RegressionDataset` validation and subsetting. |
| [`test_metrics.py`](test_metrics.py) | Tests for `RegressionMetricValues`, including undefined metrics. |
| [`test_parameters.py`](test_parameters.py) | Tests for parameter validation, forwarding to estimators, and `FeatureScaling`. |
| [`test_parameter_validation.py`](test_parameter_validation.py) | Tests for NaN and non-integer rejection in parameters. |
| [`test_monotonic_constraints.py`](test_monotonic_constraints.py) | Tests for monotonic constraints on tree models, inside bagging, and across refits with another feature count. |
| [`test_processors.py`](test_processors.py) | Tests for fit, predict, and evaluate across all methods. |
| [`test_extended_methods.py`](test_extended_methods.py) | Tests for sparse, Bayesian, kernel, generalized linear, and isotonic models, and for ensembles. |
| [`test_splitter_evaluation.py`](test_splitter_evaluation.py) | Tests for evaluation with repeated, grouped, predefined, and leave-out splitter configs and per-sample groups. |
| [`test_sample_weight.py`](test_sample_weight.py) | Tests for per-sample weights in processors and evaluation. |
| [`test_permutation_importance_calculator.py`](test_permutation_importance_calculator.py) | Tests for `PermutationImportanceCalculator` on processors and in evaluation. |
| [`test_evaluator.py`](test_evaluator.py) | Tests for `RegressionEvaluator`, reports, comparisons, and absence of test-to-train leakage. |

## Examples

```bash
python -m pytest tests/tasks/regression/ -v
```
