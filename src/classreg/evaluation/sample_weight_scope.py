from enum import Enum


class SampleWeightScope(Enum):
    """
    Where an evaluator applies per-sample weights.

    Attributes
    ----------
    TRAINING_AND_EVALUATION
        Weights shape the fitted models and the metrics alike, so performance
        is measured on the population the weights describe.
    TRAINING
        Weights shape the fitted models only, and every evaluated sample
        counts once, as when weights correct for how the training samples
        were collected but the metrics should describe the samples as given.
    """

    TRAINING_AND_EVALUATION = "training_and_evaluation"
    TRAINING = "training"
