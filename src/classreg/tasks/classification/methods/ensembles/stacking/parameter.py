from dataclasses import dataclass, field
from typing import override

from data_scaler import FeatureScaling
from sklearn.ensemble import StackingClassifier

from ......hyperparameters.validator import ParameterValidator
from ....method import ClassificationMethod
from ....method_config import ClassificationMethodConfig
from ....metrics import ClassScoreKind
from ....parameter import ClassificationParameters
from ....processors import ProbabilisticClassificationProcessor


@dataclass(frozen=True)
class StackingParameters(
    ClassificationParameters, method=ClassificationMethod.STACKING
):
    """
    Parameters for scikit-learn's StackingClassifier.

    Base methods may produce probabilities or margins, but the final method must
    produce class probabilities, which become the scores.

    Attributes
    ----------
    estimators : dict[str, ClassificationMethodConfig]
        The base methods by name, each with its own feature scaling.
    final_estimator : ClassificationMethodConfig
        The method trained on out-of-fold predictions of the base methods.
    n_splits : int
        Stratified folds used to produce the out-of-fold predictions.
    is_feature_passthrough : bool
        Whether the final method also receives the original features.
    n_jobs : int | None
        Number of parallel jobs.
    """

    estimators: dict[str, ClassificationMethodConfig]
    final_estimator: ClassificationMethodConfig = field(
        default_factory=lambda: ClassificationMethodConfig(
            ClassificationMethod.LOGISTIC_REGRESSION
        )
    )
    n_splits: int = 5
    is_feature_passthrough: bool = False
    n_jobs: int | None = None

    def __post_init__(self) -> None:
        self._validate_parameters()

    def _validate_parameters(self) -> None:
        ParameterValidator.require_integers(
            n_splits=self.n_splits,
            n_jobs=self.n_jobs,
        )
        if not self.estimators:
            raise ValueError("estimators must not be empty")
        for name in self.estimators:
            if not name or "__" in name:
                raise ValueError(
                    f"estimator name {name!r} must be non-empty and contain no '__'"
                )
        if self.n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        if (
            self.final_estimator.build_processor().score_kind
            is not ClassScoreKind.PROBABILITY
        ):
            raise ValueError("final_estimator must produce class probabilities")

    @override
    def build_processor(self) -> ProbabilisticClassificationProcessor:
        """
        Build an unfitted stacking processor.

        Returns
        -------
        ProbabilisticClassificationProcessor
            The processor.
        """
        estimator: StackingClassifier = StackingClassifier(
            estimators=self._build_named_estimators(),
            final_estimator=self.final_estimator.build_processor().underlying_estimator,
            cv=self.n_splits,
            passthrough=self.is_feature_passthrough,
            n_jobs=self.n_jobs,
        )
        return ProbabilisticClassificationProcessor(
            method=ClassificationMethod.STACKING,
            estimator=FeatureScaling.NONE.build_pipeline(estimator),
        )

    def _build_named_estimators(self) -> list[tuple[str, object]]:
        return [
            (name, config.build_processor().underlying_estimator)
            for name, config in self.estimators.items()
        ]
