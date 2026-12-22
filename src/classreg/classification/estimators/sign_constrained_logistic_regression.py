from __future__ import annotations

import warnings
from typing import Literal, Self, cast

import numpy as np
from array_type import FloatArray
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning, NotFittedError

from ..types import LabelArray
from .linear_fit import LinearFit


class SignConstrainedLogisticRegression(ClassifierMixin, BaseEstimator):
    """
    Binary L2-penalized logistic regression whose coefficients keep given signs.

    It minimizes the objective of scikit-learn's ``LogisticRegression`` with
    the L-BFGS solver, scaled the same way so that ``tol`` and ``max_iter``
    mean the same: the weighted mean log loss plus the squared norm of the
    coefficients over twice C times the total sample weight, the intercept
    unpenalized. L-BFGS-B bounds each coefficient at zero on the side its sign
    forbids. A coefficient's sign fixes the direction in which the score of the
    positive class, the later of the two labels in sorted order, moves with its
    feature.

    Parameters
    ----------
    monotonic_cst : list[int] | None
        Per feature, 1 for a non-negative coefficient, -1 for a non-positive
        one and 0 for no bound; None leaves every coefficient free.
    C : float
        Inverse regularization strength.
    tol : float
        Projected gradient tolerance of the optimizer.
    max_iter : int
        Maximum number of optimizer iterations.
    fit_intercept : bool
        Whether to fit an intercept.
    class_weight : Literal["balanced"] | None
        How samples are weighted according to their class.
    """

    def __init__(
        self,
        *,
        monotonic_cst: list[int] | None = None,
        C: float = 1.0,
        tol: float = 1e-4,
        max_iter: int = 100,
        fit_intercept: bool = True,
        class_weight: Literal["balanced"] | None = None,
    ) -> None:
        self.monotonic_cst: list[int] | None = monotonic_cst
        self.C: float = C
        self.tol: float = tol
        self.max_iter: int = max_iter
        self.fit_intercept: bool = fit_intercept
        self.class_weight: Literal["balanced"] | None = class_weight
        self._fitted_state: LinearFit | None = None

    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        """
        Fit the coefficients within their sign bounds.

        A ``ConvergenceWarning`` is issued when the optimizer stops before
        converging, as scikit-learn does.

        Parameters
        ----------
        X : ArrayLike
            Features, shaped (samples, features).
        y : ArrayLike
            Labels of exactly two classes.
        sample_weight : ArrayLike | None
            Per-sample weights, multiplied with the class weights; balanced
            class weights count classes by these weights, as scikit-learn does.

        Returns
        -------
        Self
            The fitted estimator.

        Raises
        ------
        ValueError
            If the shapes of X, y or sample_weight do not match, the labels do
            not have exactly two classes, or the constraints do not give one
            entry of -1, 0 or 1 per feature.
        """
        features: NDArray[np.float64] = np.asarray(X, dtype=np.float64)
        labels: LabelArray = np.asarray(y)
        if features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels):
            raise ValueError("X must be two-dimensional with one row per label")
        num_features: int = cast(tuple[int, int], features.shape)[1]
        signs: list[int] = self._validate_signs(num_features)
        classes: LabelArray
        class_indices: NDArray[np.intp]
        classes, class_indices = np.unique(labels, return_inverse=True)
        if len(classes) != 2:
            raise ValueError(
                f"sign-constrained logistic regression needs exactly two classes, got {len(classes)}"
            )
        target: NDArray[np.float64] = class_indices.astype(np.float64)
        weights: NDArray[np.float64] = self._weigh_samples(target, sample_weight)
        # scikit-learn's scaling: mean loss plus a penalty divided by C and the weight total.
        weight_total: float = float(weights.sum())
        penalty_scale: float = 1.0 / (self.C * weight_total)

        def objective(
            parameters: NDArray[np.float64],
        ) -> tuple[float, NDArray[np.float64]]:
            coefficients: NDArray[np.float64] = parameters[:num_features]
            margin: NDArray[np.float64] = (
                features @ coefficients + parameters[num_features:]
            )
            # log(1 + exp(m)) - t m, written stably; tanh gives the sigmoid without overflow.
            loss: NDArray[np.float64] = np.logaddexp(0.0, margin) - target * margin
            residual: NDArray[np.float64] = (
                weights * (0.5 * (1.0 + np.tanh(0.5 * margin)) - target) / weight_total
            )
            value: float = float(
                weights @ loss
            ) / weight_total + 0.5 * penalty_scale * float(coefficients @ coefficients)
            gradient: NDArray[np.float64] = np.empty_like(parameters)
            gradient[:num_features] = (
                features.T @ residual + penalty_scale * coefficients
            )
            gradient[num_features] = (
                float(residual.sum()) if self.fit_intercept else 0.0
            )
            return value, gradient

        bounds: list[tuple[float | None, float | None]] = [
            self._bound(sign) for sign in signs
        ] + [(None, None) if self.fit_intercept else (0.0, 0.0)]
        result = minimize(
            objective,
            np.zeros(num_features + 1),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={
                "maxiter": self.max_iter,
                "maxls": 50,
                "gtol": self.tol,
                "ftol": 64 * float(np.finfo(np.float64).eps),
            },
        )
        if not result.success:
            warnings.warn(
                f"L-BFGS-B failed to converge after {result.nit} iterations ({result.message}); increase max_iter or scale the features",
                ConvergenceWarning,
                stacklevel=2,
            )
        solution: NDArray[np.float64] = np.asarray(result.x, dtype=np.float64)
        self._fitted_state = LinearFit(
            classes=classes,
            coefficients=solution[:num_features],
            intercept=float(solution[num_features:].sum()),
            num_iterations=result.nit,
        )
        return self

    @property
    def classes_(self) -> LabelArray:
        """
        Get the two class labels in sorted order.

        Returns
        -------
        LabelArray
            The labels; the second is the positive class.

        Raises
        ------
        NotFittedError
            If fit has not completed yet.
        """
        return self._require_fitted().classes

    @property
    def coef_(self) -> FloatArray:
        """
        Get the coefficients in scikit-learn's binary layout.

        Returns
        -------
        FloatArray
            The coefficients with shape (1, n_features).

        Raises
        ------
        NotFittedError
            If fit has not completed yet.
        """
        return self._require_fitted().coefficients.reshape(1, -1)

    @property
    def intercept_(self) -> FloatArray:
        """
        Get the intercept in scikit-learn's binary layout.

        Returns
        -------
        FloatArray
            The intercept with shape (1,).

        Raises
        ------
        NotFittedError
            If fit has not completed yet.
        """
        return np.array([self._require_fitted().intercept])

    @property
    def n_features_in_(self) -> int:
        """
        Get the number of features seen in fit.

        Returns
        -------
        int
            The number of features.

        Raises
        ------
        NotFittedError
            If fit has not completed yet.
        """
        return len(self._require_fitted().coefficients)

    @property
    def n_iter_(self) -> NDArray[np.int_]:
        """
        Get the number of optimizer iterations in scikit-learn's binary layout.

        Returns
        -------
        NDArray[np.int_]
            The iteration count with shape (1,).

        Raises
        ------
        NotFittedError
            If fit has not completed yet.
        """
        return np.array([self._require_fitted().num_iterations])

    def __sklearn_is_fitted__(self) -> bool:
        """
        Tell scikit-learn whether fit has completed.

        Returns
        -------
        bool
            True once fit has completed.
        """
        return self._fitted_state is not None

    def decision_function(self, X: ArrayLike) -> FloatArray:
        """
        Compute the margin of the positive class.

        Parameters
        ----------
        X : ArrayLike
            Features, shaped (samples, features).

        Returns
        -------
        FloatArray
            The margins with shape (samples,).

        Raises
        ------
        NotFittedError
            If fit has not completed yet.
        ValueError
            If X does not have the number of features seen in fit.
        """
        fitted: LinearFit = self._require_fitted()
        features: NDArray[np.float64] = np.asarray(X, dtype=np.float64)
        num_features: int = len(fitted.coefficients)
        if features.ndim != 2 or features.shape[1] != num_features:
            raise ValueError(
                f"X must be two-dimensional with {num_features} features, got shape {features.shape}"
            )
        margins: FloatArray = features @ fitted.coefficients + fitted.intercept
        return margins

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        """
        Estimate the probabilities of both classes.

        Parameters
        ----------
        X : ArrayLike
            Features, shaped (samples, features).

        Returns
        -------
        FloatArray
            The probabilities with shape (samples, 2), in the order of classes_.

        Raises
        ------
        NotFittedError
            If fit has not completed yet.
        ValueError
            If X does not have the number of features seen in fit.
        """
        positive: FloatArray = 0.5 * (1.0 + np.tanh(0.5 * self.decision_function(X)))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X: ArrayLike) -> LabelArray:
        """
        Predict the more probable class.

        Parameters
        ----------
        X : ArrayLike
            Features, shaped (samples, features).

        Returns
        -------
        LabelArray
            The labels with shape (samples,).

        Raises
        ------
        NotFittedError
            If fit has not completed yet.
        ValueError
            If X does not have the number of features seen in fit.
        """
        is_positive: NDArray[np.bool_] = np.greater(self.decision_function(X), 0.0)
        return self.classes_[is_positive.astype(np.intp)]

    def _require_fitted(self) -> LinearFit:
        if self._fitted_state is None:
            raise NotFittedError("SignConstrainedLogisticRegression is not fitted yet")
        return self._fitted_state

    def _weigh_samples(
        self, target: NDArray[np.float64], sample_weight: ArrayLike | None
    ) -> NDArray[np.float64]:
        weights: NDArray[np.float64] = (
            np.ones(len(target))
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64)
        )
        if weights.shape != target.shape:
            raise ValueError("sample_weight must have one entry per label")
        if self.class_weight is None:
            return weights
        # "balanced", as scikit-learn computes it: total weight / (2 * class weight).
        total: float = float(weights.sum())
        positive_total: float = float(weights @ target)
        positive_scale: float = total / (2.0 * positive_total)
        negative_scale: float = total / (2.0 * (total - positive_total))
        return weights * (negative_scale + (positive_scale - negative_scale) * target)

    def _validate_signs(self, num_features: int) -> list[int]:
        if self.monotonic_cst is None:
            return [0] * num_features
        signs: list[int] = list(self.monotonic_cst)
        if len(signs) != num_features:
            raise ValueError(
                f"monotonic_cst has {len(signs)} entries for {num_features} features"
            )
        if any(sign not in (-1, 0, 1) for sign in signs):
            raise ValueError("monotonic_cst entries must be -1, 0 or 1")
        return signs

    @staticmethod
    def _bound(sign: int) -> tuple[float | None, float | None]:
        match sign:
            case 1:
                return (0.0, None)
            case -1:
                return (None, 0.0)
            case _:
                return (None, None)
