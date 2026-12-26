from __future__ import annotations

import numpy as np
from array_type import FloatArray, NumericArray
from numpy.typing import NDArray

from classreg.tasks.classification import (
    ClassScoreKind,
    ClassScores,
    SplitterConfig,
    SplitterMethod,
)
from classreg.tasks.classification.types import GroupArray, LabelArray

TRAINING_GROUP: int = -1
"""The group of samples that always train in the folds of ``single_class_test_folds``."""

PREDEFINED_FOLDS: SplitterConfig = SplitterConfig(
    SplitterMethod.PREDEFINED, {"training_group": TRAINING_GROUP}
)
"""Splitter that tests each group named by ``groups`` in turn."""


def separable_blobs(
    *,
    num_classes: int = 3,
    num_samples_per_class: int = 30,
    seed: int = 0,
) -> tuple[NumericArray, NDArray[np.int64]]:
    """Return well-separated 2-D Gaussian blobs and their integer labels."""
    rng: np.random.Generator = np.random.default_rng(seed)
    features: list[NumericArray] = [
        rng.standard_normal((num_samples_per_class, 2)) + 8.0 * label
        for label in range(num_classes)
    ]
    labels: NDArray[np.int64] = np.repeat(
        np.arange(num_classes, dtype=np.int64), num_samples_per_class
    )
    return np.vstack(features), labels


def noise_features(
    *,
    num_samples: int = 200,
    majority_fraction: float = 0.8,
    seed: int = 0,
) -> tuple[NumericArray, NDArray[np.int64]]:
    """Return features independent of imbalanced binary labels."""
    rng: np.random.Generator = np.random.default_rng(seed)
    num_majority: int = int(num_samples * majority_fraction)
    labels: NDArray[np.int64] = np.array(
        [0] * num_majority + [1] * (num_samples - num_majority), dtype=np.int64
    )
    return rng.standard_normal((num_samples, 3)), labels


def probability_scores(classes: LabelArray, values: list[list[float]]) -> ClassScores:
    """Return probability scores built from nested lists."""
    array: FloatArray = np.array(values, dtype=np.float64)
    return ClassScores(classes, array, ClassScoreKind.PROBABILITY)


def single_class_test_folds() -> tuple[NumericArray, NDArray[np.int64], GroupArray]:
    """
    Return data and test folds whose first test fold contains a single class.

    The folds are meant for ``PREDEFINED_FOLDS``: the first 20 samples always
    train, and the remaining samples form two test folds of 10.
    """
    features: NumericArray = np.arange(40.0).reshape(-1, 1)
    labels: NDArray[np.int64] = np.array(
        [0, 1] * 10 + [0] * 10 + [0, 1] * 5, dtype=np.int64
    )
    test_folds: GroupArray = np.repeat(
        np.array([TRAINING_GROUP, 0, 1], dtype=np.int64), [20, 10, 10]
    )
    return features, labels, test_folds
