from dataclasses import dataclass
from typing import override

from data_scaler import FeatureScaling
from sklearn.tree import ExtraTreeRegressor

from ....options import MonotonicConstraint, RandomForestMaxFeatures
from ....parameter_validator import ParameterValidator
from ....random_state import DEFAULT_RANDOM_STATE
from ...method import RegressionMethod
from ...parameter import RegressionParameters
from ...processor import RegressionProcessor
from ...tree_criterion import TreeCriterion


@dataclass(frozen=True)
class ExtraTreeParameters(RegressionParameters):
    """
    Parameters for scikit-learn's ExtraTreeRegressor.

    This is one tree with random split thresholds, which is mainly a building
    block for ensembles; see ExtraTreesParameters for the forest.

    Attributes
    ----------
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
    max_leaf_nodes : int | None
        Maximum number of leaves; no limit when None.
    ccp_alpha : float
        Complexity parameter for minimal cost-complexity pruning.
    monotonic_constraints : tuple[MonotonicConstraint, ...]
        One constraint per feature on how the predicted value moves as the
        feature grows, in column order; empty for no constraints.
    random_state : int | None
        Seed for feature sampling and split thresholds.
    """

    criterion: TreeCriterion = TreeCriterion.SQUARED_ERROR
    max_depth: int | None = None
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    max_features: RandomForestMaxFeatures | None = None
    max_leaf_nodes: int | None = None
    ccp_alpha: float = 0.0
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
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_leaf_nodes=self.max_leaf_nodes,
            random_state=self.random_state,
        )
        ParameterValidator.require_not_nan(
            ccp_alpha=self.ccp_alpha,
        )
        if self.max_depth is not None and self.max_depth <= 0:
            raise ValueError("max_depth must be greater than 0 when set")
        if self.min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2")
        if self.min_samples_leaf <= 0:
            raise ValueError("min_samples_leaf must be greater than 0")
        if self.max_leaf_nodes is not None and self.max_leaf_nodes < 2:
            raise ValueError("max_leaf_nodes must be at least 2 when set")
        if self.ccp_alpha < 0:
            raise ValueError("ccp_alpha must be non-negative")

    @override
    def build_processor(self) -> RegressionProcessor:
        """
        Build an unfitted extremely randomized tree processor.

        Returns
        -------
        RegressionProcessor
            The processor.
        """
        estimator: ExtraTreeRegressor = ExtraTreeRegressor(
            criterion=self.criterion.value,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=None if self.max_features is None else self.max_features.value,
            max_leaf_nodes=self.max_leaf_nodes,
            ccp_alpha=self.ccp_alpha,
            monotonic_cst=MonotonicConstraint.to_estimator_arguments(
                self.monotonic_constraints
            ),
            random_state=self.random_state,
        )
        return RegressionProcessor(
            method=RegressionMethod.EXTRA_TREE,
            estimator=FeatureScaling.NONE.build_pipeline(estimator),
        )
