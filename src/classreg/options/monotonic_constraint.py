from __future__ import annotations

from collections.abc import Sequence
from enum import Enum


class MonotonicConstraint(Enum):
    """
    How a model's prediction may move as one feature grows, all else fixed.

    For regression the prediction is the predicted value. For classification it
    is the score of the positive class, the later of the two labels in sorted
    order, so constraints apply to binary classification only.

    Attributes
    ----------
    INCREASING
        The prediction never falls as the feature grows.
    DECREASING
        The prediction never rises as the feature grows.
    UNCONSTRAINED
        The prediction may move either way.
    """

    INCREASING = "increasing"
    DECREASING = "decreasing"
    UNCONSTRAINED = "unconstrained"

    def to_estimator_argument(self) -> int:
        """
        Convert to one entry of the scikit-learn ``monotonic_cst`` argument.

        Returns
        -------
        int
            1 for increasing, -1 for decreasing and 0 for unconstrained.
        """
        match self:
            case MonotonicConstraint.INCREASING:
                return 1
            case MonotonicConstraint.DECREASING:
                return -1
            case MonotonicConstraint.UNCONSTRAINED:
                return 0

    @staticmethod
    def freeze(constraints: Sequence[object]) -> tuple[MonotonicConstraint, ...]:
        """
        Check that every entry is a constraint and collect them in a tuple.

        Parameters
        ----------
        constraints : Sequence[object]
            One constraint per feature, in column order.

        Returns
        -------
        tuple[MonotonicConstraint, ...]
            The same constraints, immutable and hashable.

        Raises
        ------
        TypeError
            If an entry is not a MonotonicConstraint.
        """
        frozen: list[MonotonicConstraint] = []
        for index, constraint in enumerate(constraints):
            if not isinstance(constraint, MonotonicConstraint):
                raise TypeError(
                    f"monotonic_constraints[{index}] must be a MonotonicConstraint, got {constraint!r}"
                )
            frozen.append(constraint)
        return tuple(frozen)

    @staticmethod
    def is_any_constrained(constraints: Sequence[MonotonicConstraint]) -> bool:
        """
        Tell whether at least one feature is constrained.

        Parameters
        ----------
        constraints : Sequence[MonotonicConstraint]
            One constraint per feature, in column order; empty for no constraints.

        Returns
        -------
        bool
            True if any entry is not UNCONSTRAINED.
        """
        return any(c is not MonotonicConstraint.UNCONSTRAINED for c in constraints)

    @staticmethod
    def to_estimator_arguments(
        constraints: Sequence[MonotonicConstraint],
    ) -> list[int] | None:
        """
        Convert one constraint per feature to the scikit-learn ``monotonic_cst`` argument.

        Parameters
        ----------
        constraints : Sequence[MonotonicConstraint]
            One constraint per feature, in column order; empty for no constraints.

        Returns
        -------
        list[int] | None
            The argument, or None when no feature is constrained.
        """
        if not MonotonicConstraint.is_any_constrained(constraints):
            return None
        return [c.to_estimator_argument() for c in constraints]
