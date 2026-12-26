from dataclasses import dataclass
from typing import override

from data_scaler import FeatureScaling
from sklearn.linear_model import PoissonRegressor

from ......hyperparameters.validator import ParameterValidator
from ....method import RegressionMethod
from ....parameter import RegressionParameters
from ....processor import RegressionProcessor
from ..solver import GeneralizedLinearSolver


@dataclass(frozen=True)
class PoissonParameters(RegressionParameters, method=RegressionMethod.POISSON):
    """
    Parameters for scikit-learn's PoissonRegressor.

    Targets must be non-negative; fitting raises ValueError otherwise.

    Attributes
    ----------
    alpha : float
        L2 regularization strength.
    solver : GeneralizedLinearSolver
        The optimization algorithm.
    max_iter : int
        Maximum number of solver iterations.
    tol : float
        Stopping tolerance.
    is_intercept_fitted : bool
        Whether to fit an intercept.
    scaling : FeatureScaling
        Feature scaling; the penalty depends on feature scale.
    """

    alpha: float = 1.0
    solver: GeneralizedLinearSolver = GeneralizedLinearSolver.LBFGS
    max_iter: int = 100
    tol: float = 1e-4
    is_intercept_fitted: bool = True
    scaling: FeatureScaling = FeatureScaling.STANDARD

    def __post_init__(self) -> None:
        self._validate_parameters()

    def _validate_parameters(self) -> None:
        ParameterValidator.require_integers(
            max_iter=self.max_iter,
        )
        ParameterValidator.require_not_nan(
            alpha=self.alpha,
            tol=self.tol,
        )
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be greater than 0")
        if self.tol <= 0:
            raise ValueError("tol must be greater than 0")

    @override
    def build_processor(self) -> RegressionProcessor:
        """
        Build an unfitted Poisson regression processor.

        Returns
        -------
        RegressionProcessor
            The processor.
        """
        estimator: PoissonRegressor = PoissonRegressor(
            alpha=self.alpha,
            solver=self.solver.value,
            max_iter=self.max_iter,
            tol=self.tol,
            fit_intercept=self.is_intercept_fitted,
        )
        return RegressionProcessor(
            method=RegressionMethod.POISSON,
            estimator=self.scaling.build_pipeline(estimator),
        )
