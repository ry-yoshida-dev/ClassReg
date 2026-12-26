from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

from .method import ClassificationMethod

if TYPE_CHECKING:
    from .processor import ClassificationProcessor


class ClassificationParameters(ABC):
    """
    Base class for classification parameters that build a processor.

    Each concrete subclass names its method in the class statement, such as
    ``class SVCParameters(ClassificationParameters, method=ClassificationMethod.SVC)``, which
    registers it so that the method's parameter type can be looked up.

    Attributes
    ----------
    method : ClassificationMethod
        The method these parameters configure.
    """

    method: ClassVar[ClassificationMethod]
    _types: ClassVar[dict[ClassificationMethod, type[ClassificationParameters]]] = {}

    def __init_subclass__(cls, *, method: ClassificationMethod) -> None:
        super().__init_subclass__()
        if method in ClassificationParameters._types:
            raise TypeError(f"{method.value} already has parameters")
        cls.method = method
        ClassificationParameters._types[method] = cls

    @staticmethod
    def type_of(method: ClassificationMethod) -> type[ClassificationParameters]:
        """
        Get the parameter type of a method.

        Parameters
        ----------
        method : ClassificationMethod
            The method.

        Returns
        -------
        type[ClassificationParameters]
            The registered parameter type.
        """
        return ClassificationParameters._types[method]

    @abstractmethod
    def build_processor(self) -> ClassificationProcessor:
        """
        Build an unfitted classification processor.

        Returns
        -------
        ClassificationProcessor
            The classification processor.
        """
