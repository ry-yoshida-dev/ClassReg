from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

from .method import RegressionMethod

if TYPE_CHECKING:
    from .processor import RegressionProcessor


class RegressionParameters(ABC):
    """
    Base class for regression parameters that build a processor.

    Each concrete subclass names its method in the class statement, such as
    ``class SVCParameters(RegressionParameters, method=RegressionMethod.SVC)``, which
    registers it so that the method's parameter type can be looked up.

    Attributes
    ----------
    method : RegressionMethod
        The method these parameters configure.
    """

    method: ClassVar[RegressionMethod]
    _types: ClassVar[dict[RegressionMethod, type[RegressionParameters]]] = {}

    def __init_subclass__(cls, *, method: RegressionMethod) -> None:
        super().__init_subclass__()
        if method in RegressionParameters._types:
            raise TypeError(f"{method.value} already has parameters")
        cls.method = method
        RegressionParameters._types[method] = cls

    @staticmethod
    def type_of(method: RegressionMethod) -> type[RegressionParameters]:
        """
        Get the parameter type of a method.

        Parameters
        ----------
        method : RegressionMethod
            The method.

        Returns
        -------
        type[RegressionParameters]
            The registered parameter type.
        """
        return RegressionParameters._types[method]

    @abstractmethod
    def build_processor(self) -> RegressionProcessor:
        """
        Build an unfitted regression processor.

        Returns
        -------
        RegressionProcessor
            The regression processor.
        """
