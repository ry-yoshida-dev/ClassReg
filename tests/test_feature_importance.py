from __future__ import annotations

import unittest

import numpy as np

from classreg import FeatureImportance


def _importance(observations: list[list[float]]) -> FeatureImportance:
    return FeatureImportance(
        measure="score",
        feature_names=tuple(f"f{position}" for position in range(len(observations))),
        observations=np.array(observations, dtype=np.float64),
    )


class TestFeatureImportance(unittest.TestCase):
    def test_summarizes_each_feature(self) -> None:
        importance: FeatureImportance = _importance([[1.0, 3.0], [0.0, 0.0]])
        np.testing.assert_allclose(importance.mean, [2.0, 0.0])
        std = importance.std
        assert std is not None
        np.testing.assert_allclose(std, [np.sqrt(2.0), 0.0])
        self.assertEqual(importance.num_observations, 2)
        self.assertEqual(importance.get_mean("f0"), 2.0)

    def test_std_is_unknown_for_one_observation(self) -> None:
        self.assertIsNone(_importance([[1.0], [2.0]]).std)

    def test_ranks_by_mean_keeping_column_order_on_ties(self) -> None:
        importance: FeatureImportance = _importance([[1.0], [3.0], [1.0]])
        self.assertEqual(importance.get_ranking(), ("f1", "f0", "f2"))

    def test_table_lists_most_important_first_up_to_limit(self) -> None:
        table: str = _importance([[1.0, 1.0], [3.0, 5.0]]).format_table(limit=1)
        lines: list[str] = table.splitlines()
        self.assertIn("score", lines[0])
        self.assertEqual(len(lines), 3)
        self.assertIn("f1", lines[2])
        self.assertIn("4.0000 ± 1.4142", lines[2])

    def test_combine_pools_observations(self) -> None:
        combined: FeatureImportance = _importance([[1.0], [2.0]]).combine(
            _importance([[3.0], [4.0]])
        )
        np.testing.assert_allclose(combined.observations, [[1.0, 3.0], [2.0, 4.0]])

    def test_combine_rejects_different_measures(self) -> None:
        other: FeatureImportance = FeatureImportance(
            measure="other",
            feature_names=("f0",),
            observations=np.ones((1, 1)),
        )
        with self.assertRaises(ValueError):
            _ = _importance([[1.0]]).combine(other)

    def test_observations_are_read_only(self) -> None:
        importance: FeatureImportance = _importance([[1.0]])
        with self.assertRaises(ValueError):
            importance.observations[0, 0] = 2.0

    def test_rejects_invalid_observations(self) -> None:
        with self.assertRaises(ValueError):
            _ = _importance([[np.nan]])
        with self.assertRaises(ValueError):
            _ = FeatureImportance(
                measure="score", feature_names=("a", "b"), observations=np.ones((1, 2))
            )
        with self.assertRaises(ValueError):
            _ = FeatureImportance(
                measure="score", feature_names=("a", "a"), observations=np.ones((2, 1))
            )
        with self.assertRaises(ValueError):
            _ = FeatureImportance(
                measure="score", feature_names=("a",), observations=np.ones((1, 0))
            )

    def test_unknown_feature_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            _ = _importance([[1.0]]).get_mean("missing")

    def test_builds_default_or_given_feature_names(self) -> None:
        self.assertEqual(
            FeatureImportance.build_feature_names(None, 3), ("x0", "x1", "x2")
        )
        self.assertEqual(FeatureImportance.build_feature_names(["a"], 1), ("a",))
        with self.assertRaises(ValueError):
            _ = FeatureImportance.build_feature_names(["a"], 2)


if __name__ == "__main__":
    _ = unittest.main()
