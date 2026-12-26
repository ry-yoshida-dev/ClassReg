# config

## Overview

YAML presets holding every parameter at its default, one folder per task in [tasks/](../tasks/README.md), split into the same method groups as its `methods/` folder and named after the method. Each preset names the method and its parameters and builds `ClassificationMethodConfig` or `RegressionMethodConfig`; an ensemble writes its inner methods the same way, and stacking and voting name each of theirs. `orthogonal_matching_pursuit_n_nonzero_coefs` and `orthogonal_matching_pursuit_tol` set one of its two stopping rules. Stacking and voting have no default methods, so their presets name an example set of methods, each at its defaults. Copy a preset into an application config to change it.

## Components

| Component | Presets |
|-----------|---------|
| [classification/](./classification) | One per `ClassificationMethod` |
| [regression/](./regression) | One per `RegressionMethod`, plus the stopping rules of orthogonal matching pursuit |

## Examples

```yaml
model:
  method: Bagging
  parameters:
    estimator:
      method: SVC
      parameters: {C: 2.0}
    n_estimators: 20
```

```python
config = DictConfigHandler(cfg).build_dataclass(ClassificationMethodConfig, "model")
processor = config.build_processor()
```
