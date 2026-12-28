# classification

## Overview

Unit tests for the `classreg.tasks.classification` package: data validation, metrics checked against scikit-learn, parameter validation and forwarding, processor behavior for all methods, and end-to-end evaluation with DataSplitter strategies, whose partitions DataSplitter tests itself.

## Components

| File | Description |
| --- | --- |
| [`helpers.py`](helpers.py) | Shared synthetic datasets, predefined test folds, and score builders. |
| [`test_dataset.py`](test_dataset.py) | `ClassificationDataset` validation and subsetting. |
| [`test_class_scores.py`](test_class_scores.py) | `ClassScores` lookups and immutability. |
| [`test_confusion_matrix.py`](test_confusion_matrix.py) | `ConfusionMatrix` counting, combining, lookups, equality, and hashing. |
| [`test_metric_values.py`](test_metric_values.py) | `ClassificationMetricValues` checked against scikit-learn, including undefined metrics. |
| [`test_parameter_validation.py`](test_parameter_validation.py) | Parameter range, NaN, and integer validation. |
| [`test_parameter_forwarding.py`](test_parameter_forwarding.py) | Forwarding of parameters to estimators. |
| [`test_monotonic_constraints.py`](test_monotonic_constraints.py) | Monotonic constraints on logistic regression and tree models, and `SignConstrainedLogisticRegression` against scikit-learn. |
| [`test_feature_scaling.py`](test_feature_scaling.py) | `FeatureScaling` pipelines. |
| [`test_all_processors.py`](test_all_processors.py) | Fit, predict, evaluate, and fitted state across all methods. |
| [`test_scores.py`](test_scores.py) | Probabilities and margins. |
| [`test_extended_methods.py`](test_extended_methods.py) | Naive Bayes variants, radius and centroid classifiers, Gaussian process, linear margin classifiers, and ensembles. |
| [`test_baseline.py`](test_baseline.py) | `BaselineParameters` strategies. |
| [`test_leave_one_out_evaluation.py`](test_leave_one_out_evaluation.py) | Evaluation and comparison with leave-one-out splits, where some metrics are undefined. |
| [`test_evaluate.py`](test_evaluate.py) | `ClassificationEvaluator.evaluate`, reports, splitter configs and groups, and absence of test-to-train leakage. |
| [`test_compare.py`](test_compare.py) | `ClassificationEvaluator.compare` and comparison of folds. |
| [`test_permutation_importance.py`](test_permutation_importance.py) | Permutation importance in `ClassificationEvaluator.evaluate`, including undefined metrics. |
| [`test_metric_summary.py`](test_metric_summary.py) | `MetricSummary` aggregation and formatting. |

## Examples

```bash
python -m pytest tests/tasks/classification/ -v
```
