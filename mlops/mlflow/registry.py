"""Validated MLflow 3 Model Registry operations using aliases."""

from __future__ import annotations

import json
import math
from numbers import Real
from typing import Mapping

import mlflow
from mlflow import MlflowClient
from mlflow.entities import LoggedModelStatus
from mlflow.exceptions import MlflowException

from mlops.mlflow.tracking import configure_tracking, validate_safe_metadata


LIFECYCLE_TAG = "acss.lifecycle_state"
VALIDATION_METRICS_TAG = "acss.validation_metrics"
ALLOWED_ALIASES = {"candidate", "champion"}


def validate_metrics(
    metrics: Mapping[str, float], minimums: Mapping[str, float]
) -> None:
    """Require non-empty metric thresholds and reject missing/invalid values."""
    if not minimums:
        raise ValueError("At least one validation threshold is required")
    failures: list[str] = []
    for name, minimum in minimums.items():
        if isinstance(minimum, bool) or not isinstance(minimum, Real) or not math.isfinite(minimum):
            failures.append(f"configured minimum for {name!r} is not a finite number")
            continue
        if name not in metrics:
            failures.append(f"missing required metric {name!r}")
            continue
        value = metrics[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            failures.append(f"metric {name!r} is not a finite number")
        elif value < minimum:
            failures.append(f"metric {name!r}={value} is below required minimum {minimum}")
    if failures:
        raise ValueError("Model validation failed: " + "; ".join(failures))


def register_run_model(
    run_id: str,
    model_name: str,
    *,
    minimums: Mapping[str, float],
    logged_model_name: str = "model",
    tags: Mapping[str, str] | None = None,
) -> int:
    """Register one ready MLflow 3 logged model after validating its source run.

    Validation values are read from the run itself, so a caller cannot accidentally
    provide metrics from a different run. Registration does not assign an alias.
    """
    configure_tracking()
    if not run_id or not model_name or not logged_model_name:
        raise ValueError("run_id, model_name, and logged_model_name are required")
    if not minimums:
        raise ValueError("Registration requires at least one validation threshold")

    registry_client = MlflowClient()
    run = registry_client.get_run(run_id)
    validate_metrics(run.data.metrics, minimums)

    logged_models = registry_client.search_logged_models(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"source_run_id = '{run_id}'",
        max_results=1000,
    )
    matches = [
        model
        for model in logged_models
        if model.name == logged_model_name and model.source_run_id == run_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one logged model named {logged_model_name!r} "
            f"for run {run_id}, found {len(matches)}"
        )
    logged_model = matches[0]
    if logged_model.status != LoggedModelStatus.READY:
        raise ValueError(
            f"Logged model {logged_model.model_id} is not ready: {logged_model.status}"
        )

    # MLflow 3 models have model-ID URIs. Registering runs:/<id>/model falls back to
    # this URI with a warning, so use the supported model-ID URI directly.
    version = mlflow.register_model(
        f"models:/{logged_model.model_id}", model_name
    )
    validation_snapshot = {
        name: float(run.data.metrics[name]) for name in minimums
    }
    for key, value in (tags or {}).items():
        validate_safe_metadata(str(key), value)
        registry_client.set_model_version_tag(model_name, version.version, key, str(value))
    registry_client.set_model_version_tag(
        model_name, version.version, VALIDATION_METRICS_TAG,
        json.dumps(validation_snapshot, sort_keys=True),
    )
    registry_client.set_model_version_tag(
        model_name, version.version, LIFECYCLE_TAG, "Staging"
    )
    return int(version.version)


def _get_alias_version(
    client: MlflowClient, model_name: str, alias: str
) -> str | None:
    try:
        return str(client.get_model_version_by_alias(model_name, alias).version)
    except MlflowException as exc:
        if (
            exc.error_code in {"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"}
            and "alias" in str(exc).casefold()
        ):
            return None
        raise


def _load_validation_metrics(model_version) -> dict[str, float]:
    encoded = model_version.tags.get(VALIDATION_METRICS_TAG)
    if not encoded:
        raise ValueError(
            f"Model {model_version.name} version {model_version.version} has no validation record"
        )
    try:
        metrics = json.loads(encoded)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Stored validation metrics are invalid JSON") from exc
    if not isinstance(metrics, dict):
        raise ValueError("Stored validation metrics must be an object")
    return metrics


def _require_ready_version(client: MlflowClient, model_name: str, version: int | str):
    model_version = client.get_model_version(model_name, str(version))
    status = getattr(model_version.status, "name", str(model_version.status)).upper()
    if status != "READY":
        raise ValueError(
            f"Model {model_name} version {version} is not ready (status={status})"
        )
    _load_validation_metrics(model_version)
    return model_version


def _sync_lifecycle_tags(
    client: MlflowClient, model_name: str, versions: set[str]
) -> None:
    champion = _get_alias_version(client, model_name, "champion")
    candidate = _get_alias_version(client, model_name, "candidate")
    for version in versions:
        if version == champion:
            state = "Production"
        elif version == candidate:
            state = "Staging"
        else:
            state = "Archived"
        client.set_model_version_tag(model_name, version, LIFECYCLE_TAG, state)


def promote_model(
    model_name: str,
    version: int | str,
    *,
    minimums: Mapping[str, float],
    alias: str = "candidate",
) -> None:
    """Revalidate stored run metrics, then explicitly assign candidate/champion."""
    if alias not in ALLOWED_ALIASES:
        raise ValueError(f"alias must be one of {sorted(ALLOWED_ALIASES)}")
    configure_tracking()
    registry_client = MlflowClient()
    model_version = _require_ready_version(registry_client, model_name, version)
    validation_metrics = _load_validation_metrics(model_version)
    validate_metrics(validation_metrics, minimums)

    version_text = str(model_version.version)
    previous = _get_alias_version(registry_client, model_name, alias)
    # Set the alias before changing lifecycle tags, so a failed alias update cannot
    # leave the prior production version marked as archived.
    registry_client.set_registered_model_alias(model_name, alias, version_text)
    _sync_lifecycle_tags(
        registry_client, model_name, {version_text, *([previous] if previous else [])}
    )


def rollback_champion(
    model_name: str,
    target_version: int | str,
    *,
    reason: str,
) -> None:
    """Point champion to a known, validated older version and archive the displaced one."""
    if not reason.strip():
        raise ValueError("A rollback reason is required")
    validate_safe_metadata("rollback_reason", reason)
    configure_tracking()
    registry_client = MlflowClient()
    target = _require_ready_version(registry_client, model_name, target_version)
    current_version = _get_alias_version(registry_client, model_name, "champion")
    if current_version is None:
        raise ValueError(f"Model {model_name!r} has no champion alias to roll back")
    if str(target.version) == current_version:
        raise ValueError("Rollback target is already the champion version")
    if int(target.version) >= int(current_version):
        raise ValueError("Rollback target must be an older registered version")

    registry_client.set_registered_model_alias(
        model_name, "champion", str(target.version)
    )
    _sync_lifecycle_tags(registry_client, model_name, {current_version, str(target.version)})
    registry_client.set_model_version_tag(
        model_name, target.version, "acss.rollback_reason", reason.strip()
    )
