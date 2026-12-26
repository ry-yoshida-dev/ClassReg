# monotonicity

## Overview

Monotonic constraints given as the column indices of increasing and decreasing features, expanded to scikit-learn's per-feature form once the feature count is known at fit time.

## Components

| Component | Description |
|-----------|-------------|
| [features.py](./features.py) | `MonotonicFeatures`, the increasing and decreasing column indices. |
| [binding.py](./binding.py) | `MonotonicFeaturesBinding`, which finds `MonotonicFeatures` in an estimator's parameters and expands them before each fit. |

## Examples

```yaml
monotonic_features:
  increasing: [0]
  decreasing: [3]
```
