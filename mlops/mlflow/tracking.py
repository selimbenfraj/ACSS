"""Reusable, validation-friendly MLflow tracking helpers."""

from __future__ import annotations

import json
import math
import re
from contextlib import contextmanager
from numbers import Real
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterator, Mapping

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sqlalchemy.engine import make_url

from mlops.mlflow.config import MlflowConfig, get_config


_SENSITIVE_METADATA_KEYS = (
    "password",
    "secret",
    "api_key",
    "access_key",
    "token",
    "access_token",
    "authorization",
    "ticket",
    "customer",
    "customer_email",
    "customer_id",
    "email",
    "phone",
    "text",
    "content",
    "prompt",
    "query",
    "body",
)


def configure_tracking(config: MlflowConfig | None = None) -> str:
    """Configure the process-wide MLflow client and return its tracking URI."""
    resolved = config or get_config()
    if resolved.tracking_uri.startswith("sqlite:///"):
        resolved.local_store_path.mkdir(parents=True, exist_ok=True)
        database = make_url(resolved.tracking_uri).database
        if database and database != ":memory:":
            Path(database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(resolved.tracking_uri)
    return mlflow.get_tracking_uri()


def _local_artifact_location(config: MlflowConfig) -> str | None:
    if config.tracking_uri.startswith("sqlite:"):
        return config.local_artifact_path.resolve().as_uri()
    return None


def ensure_experiment(component: str, config: MlflowConfig | None = None) -> str:
    """Get or create an experiment with artifacts rooted in the configured local store."""
    resolved = config or get_config()
    configure_tracking(resolved)
    name = resolved.experiment_name(component)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        artifact_location = _local_artifact_location(resolved)
        if artifact_location:
            resolved.local_artifact_path.mkdir(parents=True, exist_ok=True)
        try:
            experiment_id = client.create_experiment(
                name, artifact_location=artifact_location
            )
        except MlflowException as exc:
            if exc.error_code not in {"RESOURCE_ALREADY_EXISTS", "INVALID_PARAMETER_VALUE"}:
                raise
            experiment = client.get_experiment_by_name(name)
            if experiment is None:
                raise
            experiment_id = experiment.experiment_id
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def _as_param_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return str(value)


def validate_safe_metadata(key: str, value: Any) -> None:
    """Reject likely secrets, personal identifiers, and free-text metadata."""
    normalized_key = re.sub(r"[^a-z0-9_]+", "_", key.casefold())
    if any(fragment in normalized_key for fragment in _SENSITIVE_METADATA_KEYS):
        raise ValueError(f"Refusing to log sensitive metadata field {key!r}")
    if isinstance(value, str):
        if len(value) > 512:
            raise ValueError(f"Metadata value for {key!r} is too long; log a version or summary")
        if re.search(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", value, re.IGNORECASE):
            raise ValueError(f"Refusing to log an email address in {key!r}")
    if isinstance(value, Mapping):
        for nested_key, nested_value in value.items():
            validate_safe_metadata(str(nested_key), nested_value)
    elif isinstance(value, (list, tuple)):
        for nested_value in value:
            validate_safe_metadata(key, nested_value)


def log_parameters(parameters: Mapping[str, Any]) -> None:
    """Log scalar or structured values as MLflow parameters."""
    if parameters:
        for key, value in parameters.items():
            validate_safe_metadata(str(key), value)
        mlflow.log_params({key: _as_param_value(value) for key, value in parameters.items()})


def log_metrics(metrics: Mapping[str, int | float], step: int | None = None) -> None:
    """Log only finite numeric metrics supplied by the caller."""
    validated: dict[str, float] = {}
    for name, value in metrics.items():
        validate_safe_metadata(str(name), value)
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"Metric {name!r} must be numeric")
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError(f"Metric {name!r} must be finite")
        validated[name] = numeric_value
    if validated:
        mlflow.log_metrics(validated, step=step)


def log_json_artifact(value: Any, artifact_file: str) -> None:
    """Serialize structured evaluation/configuration data as a run artifact."""
    validate_safe_metadata("artifact", value)
    validate_safe_metadata("artifact_file", artifact_file)
    posix_path = PurePosixPath(artifact_file)
    windows_path = PureWindowsPath(artifact_file)
    if (
        not artifact_file
        or posix_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or ".." in posix_path.parts
        or ".." in windows_path.parts
    ):
        raise ValueError("artifact_file must be a relative path inside the run")
    mlflow.log_dict(value, artifact_file)


def log_artifact(path: str, artifact_path: str | None = None) -> None:
    """Log an existing local artifact; missing paths fail instead of being ignored."""
    from pathlib import Path

    candidate = Path(path)
    if not candidate.exists():
        raise FileNotFoundError(candidate)
    if candidate.is_dir():
        mlflow.log_artifacts(str(candidate), artifact_path=artifact_path)
    else:
        mlflow.log_artifact(str(candidate), artifact_path=artifact_path)


@contextmanager
def start_experiment_run(
    component: str,
    *,
    run_name: str | None = None,
    parameters: Mapping[str, Any] | None = None,
    tags: Mapping[str, str] | None = None,
) -> Iterator[Any]:
    """Start a run in one of the three ACSS experiments and log its parameters."""
    config = get_config()
    ensure_experiment(component, config)
    for key, value in (tags or {}).items():
        validate_safe_metadata(str(key), value)
    with mlflow.start_run(run_name=run_name, tags=dict(tags or {})) as run:
        log_parameters(parameters or {})
        yield run


def log_sklearn_model(
    model: Any,
    *,
    registered_model_name: str | None = None,
    input_example: Any | None = None,
    serialization_format: str | None = None,
    skops_trusted_types: list[str] | None = None,
) -> Any:
    """Log a scikit-learn model; registration occurs only when explicitly requested.

    ``skops_trusted_types`` should contain only reviewed custom estimator types
    required to load the artifact.
    """
    return mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        input_example=input_example,
        registered_model_name=registered_model_name,
        serialization_format=serialization_format,
        skops_trusted_types=skops_trusted_types,
    )


def log_transformers_model(
    model: Any,
    *,
    task: str,
    registered_model_name: str | None = None,
    input_example: Any | None = None,
    model_config: Mapping[str, Any] | None = None,
) -> Any:
    """Log a Hugging Face pipeline/model dictionary through MLflow's Transformers flavor.

    The optional ``transformers`` package and its model-specific dependencies are not
    installed by the core MLOps requirements. The caller owns model loading/training.
    """
    if not task:
        raise ValueError("task is required for a Transformers model")
    try:
        import mlflow.transformers
    except ImportError as exc:
        raise RuntimeError(
            "Install the compatible transformers and torch dependencies to log this model"
        ) from exc
    return mlflow.transformers.log_model(
        transformers_model=model,
        name="model",
        task=task,
        registered_model_name=registered_model_name,
        input_example=input_example,
        model_config=dict(model_config or {}),
    )
