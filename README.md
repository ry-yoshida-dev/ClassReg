# ClassReg

## Overview

ClassReg (`classreg`) wraps scikit-learn classifiers and regressors behind a small, consistent API and adds a performance evaluation layer. Parameter dataclasses validate their fields and build processors with `fit`, `predict`, and `evaluate`; evaluators estimate generalization performance by cross-validation against a feature-independent baseline and compare configurations on identical splits. Models are interpreted with permutation importance, measured on held-out data, and with SHAP values of individual predictions.

| Task | Package | Methods |
| --- | --- | --- |
| Classification | `classreg.tasks.classification` | [30 methods](src/classreg/tasks/classification/methods/README.md), from logistic regression and SVC to tree ensembles, naive Bayes, and stacking |
| Regression | `classreg.tasks.regression` | [38 methods](src/classreg/tasks/regression/methods/README.md), from linear and generalized linear models to SVR, tree ensembles, and stacking |

Each task package exports everything needed for that task; the top-level `classreg` package exports only the shared components. Scaling comes from [DataScaler](https://github.com/ry-yoshida-dev/DataScaler) and splitting from [DataSplitter](https://github.com/ry-yoshida-dev/DataSplitter); their main classes, including `SplitterConfig`, `SplitterMethod`, and `GroupArray`, are re-exported here.

## Installation

```bash
pip install .
```

SHAP explanations need the optional `shap` extra:

```bash
pip install ".[shap]"
```

## Usage

Train a classifier and measure it on separate test data:

```python
from classreg.tasks.classification import RandomForestParameters

processor = RandomForestParameters(n_estimators=200).build_processor()
processor.fit(X_train, y_train)
metrics = processor.evaluate(X_test, y_test)
print(metrics.macro_f1, metrics.roc_auc)
```

Build a model from a config section naming the method, starting from the YAML presets in [src/classreg/config/](src/classreg/config/README.md):

```python
from dataclass_initializer import DataclassInitializer
from classreg.tasks.classification import ClassificationMethodConfig

config = DataclassInitializer.build(
    ClassificationMethodConfig,
    {"method": "RandomForest", "parameters": {"n_estimators": 200}},
)
processor = config.build_processor()
```

Cross-validate a classifier against the baseline:

```python
from classreg.tasks.classification import (
    ClassificationEvaluator,
    ClassificationMetric,
    LogisticRegressionParameters,
)

report = ClassificationEvaluator().evaluate(LogisticRegressionParameters(), X, y)
print(report.format_table())
print(report.get_baseline_improvement(ClassificationMetric.MACRO_F1))
```

Rank regressors on identical splits, choosing a splitter that respects temporal order:

```python
from classreg.tasks.regression import (
    LassoParameters,
    RegressionEvaluator,
    RidgeParameters,
    SplitterConfig,
    SplitterMethod,
)

evaluator = RegressionEvaluator(
    splitter=SplitterConfig(SplitterMethod.TIME_SERIES, {"n_splits": 5})
)
comparison = evaluator.compare(
    {"ridge": RidgeParameters(), "lasso": LassoParameters(alpha=0.1)}, X, y
)
print(comparison.best.name)
```

Keep the samples of one group, such as one patient, on the same side of every split by passing the groups with the data:

```python
from classreg.tasks.classification import (
    ClassificationEvaluator,
    RandomForestParameters,
    SplitterConfig,
    SplitterMethod,
)

evaluator = ClassificationEvaluator(
    splitter=SplitterConfig(SplitterMethod.STRATIFIED_GROUP_K_FOLD)
)
report = evaluator.evaluate(RandomForestParameters(), X, y, groups=patient_ids)
```

Build an evaluator from a config section, starting from the `evaluator.yaml` preset of each task:

```python
evaluator = DataclassInitializer.build(
    ClassificationEvaluator,
    {
        "splitter": {"method": "StratifiedKFold", "parameters": {"n_splits": 10}},
        "baseline": {"method": "Baseline", "parameters": {"strategy": "most_frequent"}},
    },
)
```

Measure which features the model relies on, on the test partition of each fold:

```python
from classreg.tasks.regression import (
    PermutationImportanceCalculator,
    RandomForestParameters,
    RegressionEvaluator,
    RegressionMetric,
)

report = RegressionEvaluator().evaluate(
    RandomForestParameters(),
    X,
    y,
    importance_calculator=PermutationImportanceCalculator(
        RegressionMetric.R2, feature_names=names
    ),
)
print(report.format_table())
print(report.get_feature_importance().format_table())
```

Explain individual predictions of a fitted model with SHAP values:

```python
import shap
from classreg.explanation import ShapExplainer

processor = RandomForestParameters().build_processor()
processor.fit(X_train, y_train)
explanation = ShapExplainer(feature_names=names).explain(processor, X_test, X_train)
print(explanation.compute_feature_importance().format_table())
shap.plots.beeswarm(explanation.to_explanation())
```

Classifiers are explained per class: pass the class label, as a string, to `compute_feature_importance` and `to_explanation`.
