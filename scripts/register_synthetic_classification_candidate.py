"""Run the unified synthetic experiment and register its selected model."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.track_synthetic_classification import (  # noqa: E402
    SYNTHETIC_MODEL_NAME,
    track_synthetic_comparison,
)


MODEL_NAME = SYNTHETIC_MODEL_NAME


def register_synthetic_candidate() -> dict[str, object]:
    result = track_synthetic_comparison(register_candidate=True)
    registry = result["registry"]
    assert isinstance(registry, dict)
    return {
        **registry,
        "champion_alias_created": False,
        "selected_estimator": result["selected_estimator"],
        "selected_run_id": result["selected_run_id"],
        "dataset_provenance": "synthetic",
        "dataset_fingerprint": result["dataset_fingerprint"],
        "validation_metrics": result["validation_metrics"][result["selected_estimator"]],
        "test_metrics": result["test_metrics"],
        "code_version": result["code_version"],
        "code_state": result["working_tree_state"],
    }


def main() -> None:
    print(json.dumps(register_synthetic_candidate(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
