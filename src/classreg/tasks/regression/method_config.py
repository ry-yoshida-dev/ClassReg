from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

from dataclass_initializer import DataclassInitializer

from .method import RegressionMethod
from .parameter import RegressionParameters

if TYPE_CHECKING:
    from .processor import RegressionProcessor


@dataclass(frozen=True, eq=False)
class RegressionMethodConfig:
    """
    A regression method and its parameters, as written in a config section.

    Builds from a section such as ``{method: RandomForest, parameters: {n_estimators: 200}}``
    through DataclassInitializer or DictConfigHandler. The parameters are validated on construction, and two configs are equal when they build equal parameters.

    Attributes
    ----------
    method : RegressionMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass; missing fields take their defaults.
    """

    method: RegressionMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _ = self.build_parameters()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RegressionMethodConfig):
            return NotImplemented
        return self.build_parameters() == other.build_parameters()

    def build_parameters(self) -> RegressionParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        RegressionParameters
            The parameters.
        """
        return DataclassInitializer.build(
            RegressionParameters.type_of(self.method), self.parameters
        )

    def build_processor(self) -> RegressionProcessor:
        """
        Build an unfitted processor of the method.

        Returns
        -------
        RegressionProcessor
            The processor.
        """
        return self.build_parameters().build_processor()
