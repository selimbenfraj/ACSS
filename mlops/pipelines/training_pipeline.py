"""Small integration point for existing/future component training scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import mlflow

from mlops.mlflow.tracking import log_artifact, log_json_artifact, log_metrics


def log_training_evaluation(
    metrics: Mapping[str, int | float],
    *,
    json_artifacts: Mapping[str, Any] | None = None,
    file_artifacts: Mapping[str, str | Path] | None = None,
) -> None:
    """Log measured evaluation outputs to the active run without inventing values."""
    if mlflow.active_run() is None:
        raise RuntimeError("Call log_training_evaluation inside start_experiment_run")
    log_metrics(metrics)
    for artifact_file, value in (json_artifacts or {}).items():
        log_json_artifact(value, artifact_file)
    for artifact_path, path in (file_artifacts or {}).items():
        log_artifact(str(path), artifact_path=artifact_path)
