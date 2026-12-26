from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

from dataclass_initializer import DataclassInitializer

from .method import ClassificationMethod
from .parameter import ClassificationParameters

if TYPE_CHECKING:
    from .processor import ClassificationProcessor


@dataclass(frozen=True, eq=False)
class ClassificationMethodConfig:
    """
    A classification method and its parameters, as written in a config section.

    Builds from a section such as ``{method: RandomForest, parameters: {n_estimators: 200}}``
    through DataclassInitializer or DictConfigHandler. The parameters are validated on construction, and two configs are equal when they build equal parameters.

    Attributes
    ----------
    method : ClassificationMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass; missing fields take their defaults.
    """

    method: ClassificationMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _ = self.build_parameters()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ClassificationMethodConfig):
            return NotImplemented
        return self.build_parameters() == other.build_parameters()

    def build_parameters(self) -> ClassificationParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        ClassificationParameters
            The parameters.
        """
        return DataclassInitializer.build(
            ClassificationParameters.type_of(self.method), self.parameters
        )

    def build_processor(self) -> ClassificationProcessor:
        """
        Build an unfitted processor of the method.

        Returns
        -------
        ClassificationProcessor
            The processor.
        """
        return self.build_parameters().build_processor()
