# sample_weight

## Overview

Per-sample weights: their validation, and their routing to the pipeline steps that consume them.

## Components

| Component | Description |
|-----------|-------------|
| [validator.py](./validator.py) | `SampleWeightValidator`, checks of shape, finiteness, and non-negativity. |
| [router.py](./router.py) | `SampleWeightRouter`, which passes weights to the estimators of a pipeline that accept them. |
