from dataclasses import dataclass
from inspect import signature
from typing import override

from data_scaler import FeatureScaling, ScalingKind
from sklearn.linear_model import LogisticRegression

from ....options import MonotonicConstraint
from ....parameter_validator import ParameterValidator
from ....random_state import DEFAULT_RANDOM_STATE
from ...class_weighting import ClassWeighting
from ...estimators import SignConstrainedLogisticRegression
from ...method import ClassificationMethod
from ...parameter import ClassificationParameters
from ...processors import ProbabilisticClassificationProcessor
from .solver import LogisticRegressionSolver


@dataclass(frozen=True)
class LogisticRegressionParameters(ClassificationParameters):
    """
    Parameters for scikit-learn's LogisticRegression.

    With monotonic constraints, ``SignConstrainedLogisticRegression`` is fitted
    instead: a binary L2 model whose coefficients keep the constrained signs.
    It requires the L-BFGS solver, which already implies ``l1_ratio`` 0, and a
    scaling that rescales each feature on its own, since sample-wise scaling
    mixes the features and breaks monotonicity.

    Attributes
    ----------
    C : float
        Inverse regularization strength.
    l1_ratio : float
        Elastic-net mixing: 0 is pure L2 and 1 is pure L1.
    solver : LogisticRegressionSolver
        The optimization algorithm.
    max_iter : int
        Maximum number of solver iterations.
    tol : float
        Stopping tolerance.
    is_intercept_fitted : bool
        Whether to fit an intercept.
    class_weighting : ClassWeighting
        How samples are weighted according to their class.
    monotonic_constraints : tuple[MonotonicConstraint, ...]
        One constraint per feature on how the score of the positive class, the
        later of the two labels in sorted order, moves as the feature grows, in
        column order; empty for no constraints.
    scaling : FeatureScaling
        Feature scaling; regularization and solvers depend on feature scale.
    random_state : int | None
        Seed for the solvers that shuffle the data; unused under constraints.
    """

    C: float = 1.0
    l1_ratio: float = 0.0
    solver: LogisticRegressionSolver = LogisticRegressionSolver.LBFGS
    max_iter: int = 100
    tol: float = 1e-4
    is_intercept_fitted: bool = True
    class_weighting: ClassWeighting = ClassWeighting.UNIFORM
    monotonic_constraints: tuple[MonotonicConstraint, ...] = ()
    scaling: FeatureScaling = FeatureScaling.STANDARD
    random_state: int | None = DEFAULT_RANDOM_STATE

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "monotonic_constraints",
            MonotonicConstraint.freeze(self.monotonic_constraints),
        )
        self._validate_parameters()

    def _validate_parameters(self) -> None:
        ParameterValidator.require_integers(
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        ParameterValidator.require_not_nan(
            C=self.C,
            tol=self.tol,
        )
        if self.C <= 0:
            raise ValueError("C must be greater than 0")
        if not 0 <= self.l1_ratio <= 1:
            raise ValueError("l1_ratio must be in the range [0, 1]")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be greater than 0")
        if self.tol < 0:
            raise ValueError("tol must be non-negative")
        self._validate_solver_penalty()
        if MonotonicConstraint.is_any_constrained(self.monotonic_constraints):
            self._validate_constrained_setup()

    def _validate_solver_penalty(self) -> None:
        match self.solver:
            case LogisticRegressionSolver.SAGA:
                return
            case LogisticRegressionSolver.LIBLINEAR:
                if self.l1_ratio not in (0.0, 1.0):
                    raise ValueError("liblinear requires l1_ratio to be 0 or 1")
            case _:
                if self.l1_ratio != 0.0:
                    raise ValueError(
                        f"solver {self.solver.value} requires l1_ratio to be 0"
                    )

    def _validate_constrained_setup(self) -> None:
        if self.solver is not LogisticRegressionSolver.LBFGS:
            raise ValueError("monotonic constraints require the lbfgs solver")
        if self.scaling.kind is ScalingKind.SAMPLE_WISE:
            raise ValueError(
                f"monotonic constraints cannot use {self.scaling.value} scaling, which mixes the features of a sample"
            )

    @override
    def build_processor(self) -> ProbabilisticClassificationProcessor:
        """
        Build an unfitted logistic regression processor.

        Returns
        -------
        ProbabilisticClassificationProcessor
            The processor.
        """
        signs: list[int] | None = MonotonicConstraint.to_estimator_arguments(
            self.monotonic_constraints
        )
        estimator: LogisticRegression | SignConstrainedLogisticRegression
        if signs is None:
            estimator = LogisticRegression(
                **self._regularization_arguments(),
                l1_ratio=self.l1_ratio,
                solver=self.solver.value,
                max_iter=self.max_iter,
                tol=self.tol,
                fit_intercept=self.is_intercept_fitted,
                class_weight=self.class_weighting.to_estimator_argument(),
                random_state=self.random_state,
            )
        else:
            estimator = SignConstrainedLogisticRegression(
                monotonic_cst=signs,
                C=self.C,
                max_iter=self.max_iter,
                tol=self.tol,
                fit_intercept=self.is_intercept_fitted,
                class_weight=self.class_weighting.to_estimator_argument(),
            )
        return ProbabilisticClassificationProcessor(
            method=ClassificationMethod.LOGISTIC_REGRESSION,
            estimator=self.scaling.build_pipeline(estimator),
        )

    def _regularization_arguments(self) -> dict[str, float]:
        # scikit-learn 1.10 deprecates C in favor of alpha, its inverse, which 1.9 lacks.
        if "alpha" in signature(LogisticRegression).parameters:
            return {"alpha": 1.0 / self.C}
        return {"C": self.C}
