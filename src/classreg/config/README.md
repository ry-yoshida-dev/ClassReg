# config

## Overview

YAML presets holding every parameter at its default, one folder per task in [tasks/](../tasks/README.md) that mirrors the task's code: `methods/` is split into the same method groups as the task's `methods/` folder, with one preset per method named after it, and `evaluator.yaml` is the task's evaluator.

Each method preset names the method and its parameters and builds `ClassificationMethodConfig` or `RegressionMethodConfig`; an ensemble writes its inner methods the same way, and stacking and voting name each of theirs. `orthogonal_matching_pursuit_n_nonzero_coefs` and `orthogonal_matching_pursuit_tol` set one of its two stopping rules. Stacking and voting have no default methods, so their presets name an example set of methods, each at its defaults.

Each evaluator preset builds `ClassificationEvaluator` or `RegressionEvaluator`: the splitter as a DataSplitter `SplitterConfig`, the baseline as a method config, whether the baseline is evaluated, and where sample weights apply. Groups are per-sample data, not configuration, so they are passed to `evaluate` and `compare`. Copy a preset into an application config to change it.

## Components

| Component | Presets |
|-----------|---------|
| [classification/methods/](./classification/methods) | One per `ClassificationMethod` |
| [classification/evaluator.yaml](./classification/evaluator.yaml) | `ClassificationEvaluator` with stratified k-fold splits and a class prior baseline |
| [regression/methods/](./regression/methods) | One per `RegressionMethod`, plus the stopping rules of orthogonal matching pursuit |
| [regression/evaluator.yaml](./regression/evaluator.yaml) | `RegressionEvaluator` with shuffled k-fold splits and a mean baseline |

## Examples

```yaml
model:
  method: Bagging
  parameters:
    estimator:
      method: SVC
      parameters: {C: 2.0}
    n_estimators: 20
evaluator:
  splitter:
    method: StratifiedGroupKFold
    parameters: {n_splits: 3}
```

```python
handler = DictConfigHandler(cfg)
config = handler.build_dataclass(ClassificationMethodConfig, "model")
evaluator = handler.build_dataclass(ClassificationEvaluator, "evaluator")
report = evaluator.evaluate(config, X, y, groups=patient_ids)
```
