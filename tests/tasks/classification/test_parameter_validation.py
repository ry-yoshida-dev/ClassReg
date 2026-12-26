from __future__ import annotations

import math
import unittest
from typing import cast

import numpy as np

from classreg.hyperparameters.validator import ParameterValidator
from classreg.tasks.classification import (
    AdaBoostParameters,
    BaselineParameters,
    DecisionTreeParameters,
    ExtraTreesParameters,
    GaussianNaiveBayesParameters,
    GradientBoostingParameters,
    HistGradientBoostingParameters,
    KNearestNeighborsAlgorithm,
    KNearestNeighborsMetric,
    KNearestNeighborsParameters,
    LinearDiscriminantAnalysisParameters,
    LinearDiscriminantAnalysisSolver,
    LinearSVCLoss,
    LinearSVCParameters,
    LinearSVCPenalty,
    LogisticRegressionParameters,
    LogisticRegressionSolver,
    MultilayerPerceptronParameters,
    QuadraticDiscriminantAnalysisParameters,
    RandomForestParameters,
    StochasticGradientDescentParameters,
    SVCParameters,
)


class TestParameterValidation(unittest.TestCase):
    def test_logistic_regression(self) -> None:
        with self.assertRaises(ValueError):
            _ = LogisticRegressionParameters(C=0.0)
        with self.assertRaises(ValueError):
            _ = LogisticRegressionParameters(l1_ratio=1.5)
        with self.assertRaises(ValueError):
            _ = LogisticRegressionParameters(max_iter=0)
        with self.assertRaises(ValueError):
            _ = LogisticRegressionParameters(tol=-1.0)

    def test_logistic_regression_solver_penalty_compatibility(self) -> None:
        with self.assertRaises(ValueError):
            _ = LogisticRegressionParameters(l1_ratio=0.5)
        with self.assertRaises(ValueError):
            _ = LogisticRegressionParameters(
                l1_ratio=0.5, solver=LogisticRegressionSolver.LIBLINEAR
            )
        _ = LogisticRegressionParameters(
            l1_ratio=1.0, solver=LogisticRegressionSolver.LIBLINEAR
        )
        _ = LogisticRegressionParameters(
            l1_ratio=0.5, solver=LogisticRegressionSolver.SAGA
        )

    def test_extra_trees(self) -> None:
        with self.assertRaises(ValueError):
            _ = ExtraTreesParameters(n_estimators=0)
        with self.assertRaises(ValueError):
            _ = ExtraTreesParameters(min_samples_split=1)
        with self.assertRaises(TypeError):
            _ = ExtraTreesParameters(n_estimators=cast(int, 2.5))

    def test_gradient_boosting(self) -> None:
        with self.assertRaises(ValueError):
            _ = GradientBoostingParameters(learning_rate=0.0)
        with self.assertRaises(ValueError):
            _ = GradientBoostingParameters(subsample=1.5)
        with self.assertRaises(ValueError):
            _ = GradientBoostingParameters(subsample=math.nan)
        with self.assertRaises(ValueError):
            _ = GradientBoostingParameters(n_iter_no_change=0)

    def test_ada_boost(self) -> None:
        with self.assertRaises(ValueError):
            _ = AdaBoostParameters(n_estimators=0)
        with self.assertRaises(ValueError):
            _ = AdaBoostParameters(learning_rate=math.nan)
        with self.assertRaises(ValueError):
            _ = AdaBoostParameters(max_depth=0)

    def test_linear_discriminant_analysis(self) -> None:
        with self.assertRaises(ValueError):
            _ = LinearDiscriminantAnalysisParameters(shrinkage=0.5)
        with self.assertRaises(ValueError):
            _ = LinearDiscriminantAnalysisParameters(
                solver=LinearDiscriminantAnalysisSolver.LSQR, shrinkage=1.5
            )
        _ = LinearDiscriminantAnalysisParameters(
            solver=LinearDiscriminantAnalysisSolver.EIGEN, shrinkage=0.5
        )

    def test_quadratic_discriminant_analysis(self) -> None:
        with self.assertRaises(ValueError):
            _ = QuadraticDiscriminantAnalysisParameters(reg_param=1.5)
        with self.assertRaises(ValueError):
            _ = QuadraticDiscriminantAnalysisParameters(reg_param=math.nan)

    def test_multilayer_perceptron(self) -> None:
        with self.assertRaises(ValueError):
            _ = MultilayerPerceptronParameters(hidden_layer_sizes=())
        with self.assertRaises(ValueError):
            _ = MultilayerPerceptronParameters(hidden_layer_sizes=(4, 0))
        with self.assertRaises(TypeError):
            _ = MultilayerPerceptronParameters(hidden_layer_sizes=(cast(int, 2.5),))
        with self.assertRaises(ValueError):
            _ = MultilayerPerceptronParameters(learning_rate_init=0.0)

    def test_stochastic_gradient_descent(self) -> None:
        with self.assertRaises(ValueError):
            _ = StochasticGradientDescentParameters(alpha=0.0)
        with self.assertRaises(ValueError):
            _ = StochasticGradientDescentParameters(l1_ratio=1.5)
        with self.assertRaises(ValueError):
            _ = StochasticGradientDescentParameters(max_iter=0)

    def test_linear_svc(self) -> None:
        with self.assertRaises(ValueError):
            _ = LinearSVCParameters(C=0.0)
        with self.assertRaises(ValueError):
            _ = LinearSVCParameters(tol=0.0)
        with self.assertRaises(ValueError):
            _ = LinearSVCParameters(max_iter=0)
        with self.assertRaises(ValueError):
            _ = LinearSVCParameters(
                penalty=LinearSVCPenalty.L1, loss=LinearSVCLoss.HINGE
            )

    def test_svc(self) -> None:
        with self.assertRaises(ValueError):
            _ = SVCParameters(C=-1.0)
        with self.assertRaises(ValueError):
            _ = SVCParameters(gamma=0.0)
        with self.assertRaises(ValueError):
            _ = SVCParameters(max_iter=0)

    def test_k_nearest_neighbors(self) -> None:
        with self.assertRaises(ValueError):
            _ = KNearestNeighborsParameters(n_neighbors=0)
        with self.assertRaises(ValueError):
            _ = KNearestNeighborsParameters(
                metric=KNearestNeighborsMetric.COSINE,
                algorithm=KNearestNeighborsAlgorithm.KD_TREE,
            )

    def test_decision_tree(self) -> None:
        with self.assertRaises(ValueError):
            _ = DecisionTreeParameters(max_depth=0)
        with self.assertRaises(ValueError):
            _ = DecisionTreeParameters(min_samples_split=1)
        with self.assertRaises(ValueError):
            _ = DecisionTreeParameters(ccp_alpha=-0.1)

    def test_random_forest(self) -> None:
        with self.assertRaises(ValueError):
            _ = RandomForestParameters(n_estimators=0)
        with self.assertRaises(ValueError):
            _ = RandomForestParameters(min_samples_leaf=0)

    def test_hist_gradient_boosting(self) -> None:
        with self.assertRaises(ValueError):
            _ = HistGradientBoostingParameters(learning_rate=0.0)
        with self.assertRaises(ValueError):
            _ = HistGradientBoostingParameters(max_bins=256)
        with self.assertRaises(ValueError):
            _ = HistGradientBoostingParameters(validation_fraction=1.0)

    def test_gaussian_naive_bayes(self) -> None:
        with self.assertRaises(ValueError):
            _ = GaussianNaiveBayesParameters(var_smoothing=-1.0)

    def test_hist_gradient_boosting_remaining_ranges(self) -> None:
        with self.assertRaises(ValueError):
            _ = HistGradientBoostingParameters(max_iter=0)
        with self.assertRaises(ValueError):
            _ = HistGradientBoostingParameters(max_leaf_nodes=1)
        with self.assertRaises(ValueError):
            _ = HistGradientBoostingParameters(max_depth=0)
        with self.assertRaises(ValueError):
            _ = HistGradientBoostingParameters(min_samples_leaf=0)
        with self.assertRaises(ValueError):
            _ = HistGradientBoostingParameters(n_iter_no_change=0)
        with self.assertRaises(ValueError):
            _ = HistGradientBoostingParameters(l2_regularization=-1.0)
        with self.assertRaises(ValueError):
            _ = HistGradientBoostingParameters(tol=-1.0)

    def test_decision_tree_remaining_ranges(self) -> None:
        with self.assertRaises(ValueError):
            _ = DecisionTreeParameters(min_samples_leaf=0)
        with self.assertRaises(ValueError):
            _ = DecisionTreeParameters(max_leaf_nodes=1)

    def test_random_forest_remaining_ranges(self) -> None:
        with self.assertRaises(ValueError):
            _ = RandomForestParameters(max_depth=0)
        with self.assertRaises(ValueError):
            _ = RandomForestParameters(min_samples_split=1)

    def test_svc_remaining_ranges(self) -> None:
        with self.assertRaises(ValueError):
            _ = SVCParameters(degree=-1)
        with self.assertRaises(ValueError):
            _ = SVCParameters(tol=0.0)

    def test_k_nearest_neighbors_leaf_size(self) -> None:
        with self.assertRaises(ValueError):
            _ = KNearestNeighborsParameters(leaf_size=0)

    def test_nan_is_rejected_at_construction(self) -> None:
        nan: float = float("nan")
        with self.assertRaises(ValueError):
            _ = LogisticRegressionParameters(C=nan)
        with self.assertRaises(ValueError):
            _ = HistGradientBoostingParameters(learning_rate=nan)
        with self.assertRaises(ValueError):
            _ = SVCParameters(gamma=nan)
        with self.assertRaises(ValueError):
            _ = DecisionTreeParameters(ccp_alpha=nan)
        with self.assertRaises(ValueError):
            _ = GaussianNaiveBayesParameters(var_smoothing=nan)

    def test_non_integer_is_rejected_at_construction(self) -> None:
        not_integer: int = cast(int, 1.5)
        with self.assertRaises(TypeError):
            _ = RandomForestParameters(n_estimators=not_integer)
        with self.assertRaises(TypeError):
            _ = KNearestNeighborsParameters(n_neighbors=not_integer)
        with self.assertRaises(TypeError):
            _ = BaselineParameters(random_state=not_integer)

    def test_integer_validator_accepts_integers_and_none(self) -> None:
        ParameterValidator.require_integers(
            plain=1, numpy_integer=np.int64(1), optional=None
        )

    def test_integer_validator_rejects_booleans(self) -> None:
        with self.assertRaises(TypeError):
            ParameterValidator.require_integers(flag=True)


if __name__ == "__main__":
    _ = unittest.main()
