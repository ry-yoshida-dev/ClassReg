from dataclasses import dataclass
from typing import override

from data_scaler import FeatureScaling
from sklearn.ensemble import ExtraTreesClassifier

from ....options import MonotonicConstraint, RandomForestMaxFeatures
from ....parameter_validator import ParameterValidator
from ....random_state import DEFAULT_RANDOM_STATE
from ...class_weighting import ClassWeighting
from ...method import ClassificationMethod
from ...parameter import ClassificationParameters
from ...processors import ProbabilisticClassificationProcessor
from ...tree_criterion import TreeCriterion


@dataclass(frozen=True)
class ExtraTreesParameters(ClassificationParameters):
    """
    Parameters for scikit-learn's ExtraTreesClassifier.

    Attributes
    ----------
    n_estimators : int
        Number of trees.
    criterion : TreeCriterion
        Split quality criterion.
    max_depth : int | None
        Maximum tree depth; no limit when None.
    min_samples_split : int
        Minimum number of samples required to split a node.
    min_samples_leaf : int
        Minimum number of samples required at a leaf.
    max_features : RandomForestMaxFeatures | None
        Features considered per split; all features when None.
    is_bootstrapped : bool
        Whether each tree is trained on a bootstrap sample.
    class_weighting : ClassWeighting
        How samples are weighted according to their class.
    n_jobs : int | None
        Number of parallel jobs.
    monotonic_constraints : tuple[MonotonicConstraint, ...]
        One constraint per feature on how the score of the positive class, the
        later of the two labels in sorted order, moves as the feature grows, in
        column order; empty for no constraints. Constraints require binary
        labels.
    random_state : int | None
        Seed for bootstrapping, feature sampling, and split thresholds.
    """

    n_estimators: int = 100
    criterion: TreeCriterion = TreeCriterion.GINI
    max_depth: int | None = None
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    max_features: RandomForestMaxFeatures | None = RandomForestMaxFeatures.SQRT
    is_bootstrapped: bool = False
    class_weighting: ClassWeighting = ClassWeighting.UNIFORM
    n_jobs: int | None = None
    monotonic_constraints: tuple[MonotonicConstraint, ...] = ()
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
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        if self.n_estimators <= 0:
            raise ValueError("n_estimators must be greater than 0")
        if self.max_depth is not None and self.max_depth <= 0:
            raise ValueError("max_depth must be greater than 0 when set")
        if self.min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2")
        if self.min_samples_leaf <= 0:
            raise ValueError("min_samples_leaf must be greater than 0")

    @override
    def build_processor(self) -> ProbabilisticClassificationProcessor:
        """
        Build an unfitted extra trees processor.

        Returns
        -------
        ProbabilisticClassificationProcessor
            The processor.
        """
        estimator: ExtraTreesClassifier = ExtraTreesClassifier(
            n_estimators=self.n_estimators,
            criterion=self.criterion.value,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=None if self.max_features is None else self.max_features.value,
            bootstrap=self.is_bootstrapped,
            class_weight=self.class_weighting.to_estimator_argument(),
            n_jobs=self.n_jobs,
            monotonic_cst=MonotonicConstraint.to_estimator_arguments(
                self.monotonic_constraints
            ),
            random_state=self.random_state,
        )
        return ProbabilisticClassificationProcessor(
            method=ClassificationMethod.EXTRA_TREES,
            estimator=FeatureScaling.NONE.build_pipeline(estimator),
        )
