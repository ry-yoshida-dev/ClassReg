from dataclasses import dataclass
from typing import override

from data_scaler import FeatureScaling
from sklearn.ensemble import VotingRegressor

from ......hyperparameters.validator import ParameterValidator
from ....method import RegressionMethod
from ....method_config import RegressionMethodConfig
from ....parameter import RegressionParameters
from ....processor import RegressionProcessor


@dataclass(frozen=True)
class VotingParameters(RegressionParameters, method=RegressionMethod.VOTING):
    """
    Parameters for scikit-learn's VotingRegressor.

    Predictions are the weighted average of the predictions of all methods.

    Attributes
    ----------
    estimators : dict[str, RegressionMethodConfig]
        The methods that vote by name, each with its own feature scaling.
    weights : dict[str, float] | None
        Weight of each method by name; equal weights when None.
    n_jobs : int | None
        Number of parallel jobs.
    """

    estimators: dict[str, RegressionMethodConfig]
    weights: dict[str, float] | None = None
    n_jobs: int | None = None

    def __post_init__(self) -> None:
        self._validate_parameters()

    def _validate_parameters(self) -> None:
        ParameterValidator.require_integers(
            n_jobs=self.n_jobs,
        )
        if not self.estimators:
            raise ValueError("estimators must not be empty")
        for name in self.estimators:
            if not name or "__" in name:
                raise ValueError(
                    f"estimator name {name!r} must be non-empty and contain no '__'"
                )
        if self.weights is not None:
            if self.weights.keys() != self.estimators.keys():
                raise ValueError("weights must have one value per estimator name")
            for weight in self.weights.values():
                ParameterValidator.require_not_nan(weight=weight)
                if weight < 0:
                    raise ValueError("weights must be non-negative")
            if not any(self.weights.values()):
                raise ValueError("weights must not all be 0")

    @override
    def build_processor(self) -> RegressionProcessor:
        """
        Build an unfitted voting processor.

        Returns
        -------
        RegressionProcessor
            The processor.
        """
        estimator: VotingRegressor = VotingRegressor(
            estimators=self._build_named_estimators(),
            weights=None
            if self.weights is None
            else [self.weights[name] for name in self.estimators],
            n_jobs=self.n_jobs,
        )
        return RegressionProcessor(
            method=RegressionMethod.VOTING,
            estimator=FeatureScaling.NONE.build_pipeline(estimator),
        )

    def _build_named_estimators(self) -> list[tuple[str, object]]:
        return [
            (name, config.build_processor().estimator)
            for name, config in self.estimators.items()
        ]
