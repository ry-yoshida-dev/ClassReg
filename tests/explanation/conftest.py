"""Skip these tests when the optional shap dependency is not installed."""

import importlib.util

collect_ignore_glob: list[str] = (
    [] if importlib.util.find_spec("shap") is not None else ["test_*.py"]
)
