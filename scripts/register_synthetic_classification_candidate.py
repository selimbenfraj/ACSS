"""Explicitly register the synthetic-v1 classifier as a candidate alias."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from mlflow import MlflowClient

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from ai_engine.classification.data import TextClassificationSplit  # noqa: E402
from ai_engine.classification.preprocessing import ClassificationEstimatorConfig  # noqa: E402
from ai_engine.classification.service import run_classification_service  # noqa: E402
from ai_engine.classification.tracking import log_classification_result  # noqa: E402
from mlops.mlflow.config import get_config  # noqa: E402
from mlops.mlflow.registry import promote_model, register_run_model  # noqa: E402
from scripts.synthetic_classification_baseline import (  # noqa: E402
    MODEL_CONFIG,
    SPLIT_SEED,
    create_synthetic_splits,
)


MODEL_NAME = "acss-synthetic-classification-synthetic-v1"
# Required only to exercise the Registry's threshold validation; this is not a
# business acceptance criterion for ACSS.
REGISTRATION_API_MINIMUMS = {"f1_macro": 0.0}


def register_synthetic_candidate() -> dict[str, object]:
    splits = create_synthetic_splits()
    result = run_classification_service(
        TextClassificationSplit(splits["train"].texts, splits["train"].labels),
        TextClassificationSplit(
            splits["validation"].texts,
            splits["validation"].labels,
        ),
        config=ClassificationEstimatorConfig("LinearSVC", MODEL_CONFIG),
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        split_seed=SPLIT_SEED,
        test_size=len(splits["test"].examples),
        tracking=False,
    )
    run_id = log_classification_result(result, log_model=True)
    version = register_run_model(
        run_id,
        MODEL_NAME,
        minimums=REGISTRATION_API_MINIMUMS,
    )
    # Explicit candidate assignment; there is no champion action in this script.
    promote_model(
        MODEL_NAME,
        version,
        minimums=REGISTRATION_API_MINIMUMS,
        alias="candidate",
    )

    client = MlflowClient(tracking_uri=get_config().tracking_uri)
    candidate = client.get_model_version(MODEL_NAME, str(version))
    if str(client.get_model_version_by_alias(MODEL_NAME, "candidate").version) != str(version):
        raise AssertionError("Candidate alias does not resolve to the registered version")
    if "champion" in candidate.aliases:
        raise AssertionError("Synthetic registration must never set champion")
    if candidate.tags.get("acss.dataset.provenance") != "synthetic":
        raise AssertionError("Registered candidate provenance is not synthetic")

    return {
        "model_name": MODEL_NAME,
        "version": str(version),
        "candidate_alias": str(version),
        "champion_alias_created": False,
        "source_run_id": run_id,
        "dataset_provenance": "synthetic",
        "validation_metrics": {
            name: float(value)
            for name, value in result.validation_metrics.items()
            if name in {"accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"}
        },
        "code_version": result.code_version,
        "code_state": result.code_state,
    }


def main() -> None:
    print(json.dumps(register_synthetic_candidate(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
