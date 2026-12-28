# evaluation

## Overview

Task-independent estimation of generalization performance. `SupervisedEvaluator` measures a model and a baseline on the same splits, optionally with the permutation importance of each feature on the test partitions, and compares model configurations by one metric. The splitter is a DataSplitter `SplitterConfig` and the baseline a method config, so evaluators build from a config section; groups are per-sample data and go to `evaluate` and `compare` with the features and targets.

## Components

| Component | Description |
|-----------|-------------|
| [evaluator.py](./evaluator.py) | `SupervisedEvaluator`, with `evaluate` and `compare`; task packages provide the concrete subclasses. |
| [report.py](./report.py) | `EvaluationReport`, a model next to its baseline. |
| [comparison.py](./comparison.py) | `ModelComparison`, candidates ranked by one metric. |
| [ranked_model.py](./ranked_model.py) | `RankedModel`, one candidate in a comparison. |
| [model_evaluation.py](./model_evaluation.py) | `ModelEvaluation`, one configuration across all folds. |
| [fold.py](./fold.py) | `FoldEvaluation`, train and test metrics of one split. |
| [metric_summary.py](./metric_summary.py) | `MetricSummary`, the aggregate of a metric over folds. |
| [permutation_importance_calculator.py](./permutation_importance_calculator.py) | `PermutationImportanceCalculator`, the worsening of a metric when one feature is shuffled. |
| [partition.py](./partition.py) | `EvaluationPartition` enum: train or test. |
| [protocols/](./protocols/README.md) | Structural types that connect evaluation to the task packages. |
