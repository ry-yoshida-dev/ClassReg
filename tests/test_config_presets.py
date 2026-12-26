from __future__ import annotations

import unittest
from importlib.resources import files
from importlib.resources.abc import Traversable
from typing import cast

from dataclass_initializer import DataclassInitializer
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from classreg.tasks.classification import (
    ClassificationEvaluator,
    ClassificationMethod,
    ClassificationMethodConfig,
    ClassificationParameters,
    SVCParameters,
)
from classreg.tasks.regression import (
    OrthogonalMatchingPursuitParameters,
    RegressionEvaluator,
    RegressionMethod,
    RegressionMethodConfig,
)

_CONFIG: Traversable = files("classreg") / "config"


def _handler(preset: Traversable) -> DictConfigHandler:
    cfg = OmegaConf.create({"model": OmegaConf.create(preset.read_text())})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg)


def _presets(task: str) -> dict[str, Traversable]:
    presets: dict[str, Traversable] = {}
    pending: list[Traversable] = [_CONFIG / task / "methods"]
    while pending:
        for entry in pending.pop().iterdir():
            if entry.is_dir():
                pending.append(entry)
            elif entry.name.endswith(".yaml"):
                presets[entry.name.removesuffix(".yaml")] = entry
    return presets


def _required_parameters(
    parameters: dict[str, object | None],
) -> dict[str, object | None]:
    """Keep only ``estimators``, the one field without a default, at each method's defaults."""
    estimators = parameters.get("estimators")
    if not isinstance(estimators, dict):
        return {}
    required: dict[str, object | None] = {}
    for name, estimator in cast(dict[str, object], estimators).items():
        assert isinstance(estimator, dict)
        required[name] = {"method": cast(dict[str, object], estimator)["method"]}
    return {"estimators": required}


class TestClassificationPresets(unittest.TestCase):
    def test_every_method_has_a_preset_of_its_defaults(self) -> None:
        presets = _presets("classification")
        for method in ClassificationMethod:
            with self.subTest(method=method.value):
                name = ClassificationParameters.type_of(method).__name__
                config = _handler(presets[_snake(method.name)]).build_dataclass(
                    ClassificationMethodConfig, "model"
                )
                self.assertIs(config.method, method)
                self.assertEqual(type(config.build_parameters()).__name__, name)
                self.assertEqual(
                    config,
                    ClassificationMethodConfig(
                        method, _required_parameters(config.parameters)
                    ),
                )

    def test_every_preset_builds_a_processor(self) -> None:
        for name, preset in _presets("classification").items():
            with self.subTest(preset=name):
                config = _handler(preset).build_dataclass(
                    ClassificationMethodConfig, "model"
                )
                self.assertIs(config.build_processor().method, config.method)


class TestRegressionPresets(unittest.TestCase):
    def test_every_method_has_a_preset_of_its_defaults(self) -> None:
        presets = _presets("regression")
        for method in RegressionMethod:
            with self.subTest(method=method.value):
                config = _handler(presets[_snake(method.name)]).build_dataclass(
                    RegressionMethodConfig, "model"
                )
                self.assertIs(config.method, method)
                self.assertEqual(
                    config,
                    RegressionMethodConfig(
                        method, _required_parameters(config.parameters)
                    ),
                )

    def test_every_preset_builds_a_processor(self) -> None:
        for name, preset in _presets("regression").items():
            with self.subTest(preset=name):
                config = _handler(preset).build_dataclass(
                    RegressionMethodConfig, "model"
                )
                self.assertIs(config.build_processor().method, config.method)

    def test_orthogonal_matching_pursuit_presets_set_one_stopping_rule(self) -> None:
        presets = _presets("regression")
        by_count = _handler(
            presets["orthogonal_matching_pursuit_n_nonzero_coefs"]
        ).build_dataclass(RegressionMethodConfig, "model")
        by_residual = _handler(
            presets["orthogonal_matching_pursuit_tol"]
        ).build_dataclass(RegressionMethodConfig, "model")
        self.assertEqual(
            by_count.build_parameters(),
            OrthogonalMatchingPursuitParameters(n_nonzero_coefs=10),
        )
        self.assertEqual(
            by_residual.build_parameters(),
            OrthogonalMatchingPursuitParameters(tol=0.001),
        )


class TestEvaluatorPresets(unittest.TestCase):
    def test_classification_preset_equals_the_defaults(self) -> None:
        evaluator = _handler(
            _CONFIG / "classification" / "evaluator.yaml"
        ).build_dataclass(ClassificationEvaluator, "model")
        self.assertEqual(evaluator, ClassificationEvaluator())

    def test_regression_preset_equals_the_defaults(self) -> None:
        evaluator = _handler(_CONFIG / "regression" / "evaluator.yaml").build_dataclass(
            RegressionEvaluator, "model"
        )
        self.assertEqual(evaluator, RegressionEvaluator())


class TestMethodConfig(unittest.TestCase):
    def test_missing_parameters_take_the_defaults(self) -> None:
        config = DataclassInitializer.build(
            ClassificationMethodConfig, {"method": "SVC"}
        )
        self.assertEqual(config.build_parameters(), SVCParameters())

    def test_nested_method_builds_inside_an_ensemble(self) -> None:
        config = DataclassInitializer.build(
            ClassificationMethodConfig,
            {
                "method": "Bagging",
                "parameters": {
                    "estimator": {"method": "SVC", "parameters": {"C": 2.0}},
                    "n_estimators": 3,
                },
            },
        )
        self.assertEqual(config.build_processor().method, ClassificationMethod.BAGGING)

    def test_invalid_parameters_are_rejected_on_construction(self) -> None:
        with self.assertRaises(ValueError):
            _ = ClassificationMethodConfig(ClassificationMethod.SVC, {"C": -1.0})
        with self.assertRaises(ValueError):
            _ = RegressionMethodConfig(RegressionMethod.RIDGE, {"unknown": 1})


def _snake(member_name: str) -> str:
    return member_name.lower()


if __name__ == "__main__":
    _ = unittest.main()
