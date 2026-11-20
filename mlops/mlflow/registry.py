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
SOURCE_RUN_TAG = "acss.source_run_id"
LOGGED_MODEL_ID_TAG = "acss.logged_model_id"
APPROVAL_RECORD_TAG = "acss.approval.record"
ROLLBACK_INTENT_TAG = "acss.rollback.intent"
PROVENANCE_TAG_KEYS = (
    "acss.component",
    "acss.task",
    "acss.dataset.provenance",
    "acss.dataset.version",
    "acss.model.family",
    "acss.anonymizer.version",
    "acss.code.version",
    "acss.code.state",
)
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


def _model_versions_for_name(client: MlflowClient, model_name: str):
    if "'" in model_name or "\\" in model_name:
        raise ValueError("model_name cannot contain quotes or backslashes")
    return client.search_model_versions(
        filter_string=f"name = '{model_name}'",
        max_results=10_000,
    )


def _recover_existing_registration(
    client: MlflowClient,
    *,
    model_name: str,
    run_id: str,
    logged_model_id: str,
    expected_source: str,
    expected_tags: Mapping[str, str],
    validation_snapshot: Mapping[str, float],
) -> int | None:
    versions = _model_versions_for_name(client, model_name)
    matches = [
        version
        for version in versions
        if getattr(version, "run_id", None) == run_id
        or version.tags.get(SOURCE_RUN_TAG) == run_id
    ]
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError(
            f"Multiple versions already reference source run {run_id!r} "
            f"for model {model_name!r}; manual reconciliation is required"
        )

    existing = matches[0]
    if getattr(existing, "run_id", None) != run_id:
        raise ValueError("Existing registration source run conflicts with the retry")
    if existing.source != expected_source:
        raise ValueError("Existing registration references a different logged model")
    tagged_model_id = existing.tags.get(LOGGED_MODEL_ID_TAG)
    if tagged_model_id and tagged_model_id != logged_model_id:
        raise ValueError("Existing registration logged-model ID conflicts with the retry")
    for key, value in expected_tags.items():
        stored = existing.tags.get(key)
        if stored is not None and stored != value:
            raise ValueError(f"Existing registration metadata conflicts for {key!r}")
    encoded_metrics = existing.tags.get(VALIDATION_METRICS_TAG)
    if encoded_metrics:
        try:
            stored_metrics = json.loads(encoded_metrics)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Existing registration validation metadata is invalid") from exc
        if stored_metrics != dict(validation_snapshot):
            raise ValueError("Existing registration validation metrics conflict with the retry")
    status = getattr(existing.status, "name", str(existing.status)).upper()
    if status != "READY":
        raise RuntimeError(
            f"Matching model version {existing.version} exists with status {status}; "
            "wait for readiness and retry registration"
        )

    missing_tags = {
        **expected_tags,
        LOGGED_MODEL_ID_TAG: logged_model_id,
        VALIDATION_METRICS_TAG: json.dumps(dict(validation_snapshot), sort_keys=True),
    }
    if LIFECYCLE_TAG not in existing.tags:
        missing_tags[LIFECYCLE_TAG] = "Staging"
    for key, value in missing_tags.items():
        if key not in existing.tags:
            client.set_model_version_tag(model_name, existing.version, key, value)
    return int(existing.version)


def register_run_model(
    run_id: str,
    model_name: str,
    *,
    minimums: Mapping[str, float],
    logged_model_name: str = "model",
    tags: Mapping[str, str] | None = None,
    await_registration_for: int = 300,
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
    if (
        isinstance(await_registration_for, bool)
        or not isinstance(await_registration_for, int)
        or await_registration_for < 0
    ):
        raise ValueError("await_registration_for must be a non-negative integer")

    registry_client = MlflowClient()
    run = registry_client.get_run(run_id)
    validate_metrics(run.data.metrics, minimums)

    version_tags = {
        key: run.data.tags[key]
        for key in PROVENANCE_TAG_KEYS
        if key in run.data.tags
    }
    version_tags[SOURCE_RUN_TAG] = run_id
    for key, value in (tags or {}).items():
        validate_safe_metadata(str(key), value)
        value_text = str(value)
        if key in version_tags and version_tags[key] != value_text:
            raise ValueError(f"Registration tag {key!r} conflicts with source-run metadata")
        version_tags[key] = value_text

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

    validation_snapshot = {
        name: float(run.data.metrics[name]) for name in minimums
    }
    version_tags[LOGGED_MODEL_ID_TAG] = logged_model.model_id
    for key, value in version_tags.items():
        validate_safe_metadata(key, value)
    expected_source = f"models:/{logged_model.model_id}"
    recovered = _recover_existing_registration(
        registry_client,
        model_name=model_name,
        run_id=run_id,
        logged_model_id=logged_model.model_id,
        expected_source=expected_source,
        expected_tags=version_tags,
        validation_snapshot=validation_snapshot,
    )
    if recovered is not None:
        return recovered

    # MLflow 3 models have model-ID URIs. Registering runs:/<id>/model falls back to
    # this URI with a warning, so use the supported model-ID URI directly.
    version = mlflow.register_model(
        expected_source,
        model_name,
        await_registration_for=await_registration_for,
    )
    status = getattr(version.status, "name", str(version.status)).upper()
    if status != "READY":
        raise RuntimeError(
            f"Registered model {model_name} version {version.version} is {status}; "
            "registration may be retried after the version becomes READY"
        )
    for key, value in version_tags.items():
        validate_safe_metadata(key, value)
        registry_client.set_model_version_tag(model_name, version.version, key, value)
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
    client: MlflowClient,
    model_name: str,
    versions: set[str] | None = None,
) -> None:
    champion = _get_alias_version(client, model_name, "champion")
    candidate = _get_alias_version(client, model_name, "candidate")
    versions_to_sync = versions or {
        str(model_version.version)
        for model_version in _model_versions_for_name(client, model_name)
    }
    for version in versions_to_sync:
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
    approval_record: str | None = None,
) -> None:
    """Revalidate metrics and explicitly set an alias.

    Champion promotion rejects synthetic or missing provenance and requires a
    traceable human approval reference. This records a reference; it cannot
    authenticate the approver or approval system.
    """
    if alias not in ALLOWED_ALIASES:
        raise ValueError(f"alias must be one of {sorted(ALLOWED_ALIASES)}")
    configure_tracking()
    registry_client = MlflowClient()
    model_version = _require_ready_version(registry_client, model_name, version)
    validation_metrics = _load_validation_metrics(model_version)
    validate_metrics(validation_metrics, minimums)

    if alias == "champion":
        source_run_id = model_version.tags.get(SOURCE_RUN_TAG) or getattr(
            model_version, "run_id", None
        )
        if not source_run_id:
            raise ValueError("Champion promotion requires source-run provenance")
        source_run = registry_client.get_run(source_run_id)
        source_provenance = source_run.data.tags.get("acss.dataset.provenance")
        version_provenance = model_version.tags.get("acss.dataset.provenance")
        if not source_provenance or source_provenance != version_provenance:
            raise ValueError("Champion promotion requires matching source provenance metadata")
        if source_provenance.casefold() == "synthetic":
            raise ValueError("Synthetic models cannot be promoted to champion")
        if not isinstance(approval_record, str) or not approval_record.strip():
            raise ValueError("Champion promotion requires an explicit human approval record")
        validate_safe_metadata("approval_record", approval_record)
        registry_client.set_model_version_tag(
            model_name,
            model_version.version,
            APPROVAL_RECORD_TAG,
            approval_record.strip(),
        )

    version_text = str(model_version.version)
    # Set the alias before changing lifecycle tags, so a failed alias update cannot
    # leave the prior production version marked as archived.
    registry_client.set_registered_model_alias(model_name, alias, version_text)
    _sync_lifecycle_tags(registry_client, model_name)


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
    target_version = str(target.version)
    existing_intent = getattr(target, "tags", {}).get(ROLLBACK_INTENT_TAG)
    if existing_intent:
        try:
            intent = json.loads(existing_intent)
        except json.JSONDecodeError as exc:
            raise ValueError("Stored rollback intent is invalid; manual reconciliation is required") from exc
        if (
            intent.get("to_version") != target_version
            or intent.get("reason") != reason.strip()
            or not intent.get("from_version")
        ):
            raise ValueError("A different rollback intent is pending; manual reconciliation is required")
        if current_version not in {intent.get("from_version"), target_version}:
            raise ValueError("Champion alias changed during rollback recovery")
    else:
        if target_version == current_version:
            raise ValueError("Rollback target is already the champion version")
        if int(target_version) >= int(current_version):
            raise ValueError("Rollback target must be an older registered version")
        intent = {
            "from_version": current_version,
            "to_version": target_version,
            "reason": reason.strip(),
        }
        registry_client.set_model_version_tag(
            model_name,
            target_version,
            ROLLBACK_INTENT_TAG,
            json.dumps(intent, sort_keys=True),
        )

    if current_version != target_version:
        registry_client.set_registered_model_alias(
            model_name, "champion", target_version
        )
    _sync_lifecycle_tags(registry_client, model_name)
    registry_client.set_model_version_tag(
        model_name, target_version, "acss.rollback_reason", reason.strip()
    )
    registry_client.delete_model_version_tag(
        model_name, target_version, ROLLBACK_INTENT_TAG
    )
