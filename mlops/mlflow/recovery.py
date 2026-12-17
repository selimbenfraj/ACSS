"""Read-only recovery and integrity helpers for historical MLflow candidates.

These helpers inspect tracking metadata and artifacts. They intentionally do
not expose registration, alias, promotion, or training operations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import unquote, urlparse


_BLOCKED_KEY_PARTS = (
    "password",
    "secret",
    "token",
    "credential",
    "authorization",
    "email",
    "ticket_text",
    "raw_text",
    "prompt",
    "document",
    "input_example",
    "approval.record",
)
_EMAIL_PATTERN = re.compile(r"\b[^\s@]+@[^\s@]+\.[^\s@]+\b")
_URI_CREDENTIAL_PATTERN = re.compile(r"://[^/@\s]+:[^/@\s]+@")
_SAFE_ARTIFACT_PATH = re.compile(r"[A-Za-z0-9._/-]{1,240}\Z")


class RecoveryInspectionError(RuntimeError):
    """Raised when recovery metadata cannot be inspected safely."""


class SkopsArtifactError(RecoveryInspectionError):
    """Raised when a skops artifact fails integrity or trust validation."""


@dataclass(frozen=True)
class ArtifactRecord:
    path: str
    available: bool
    size_bytes: int | None = None
    sha256: str | None = None
    error_type: str | None = None
    serialization_format: str | None = None
    python_version: str | None = None
    sklearn_version: str | None = None
    signature_available: bool | None = None
    signature_input_fields: tuple[str, ...] = ()
    input_example_available: bool = False


def sha256_file(path: str | Path) -> str:
    """Hash a file incrementally without loading its full contents in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file_hash(
    path: str | Path, expected_sha256: str | None = None
) -> dict[str, Any]:
    """Return file availability, size and digest without changing the artifact."""
    artifact = Path(path)
    if not artifact.is_file():
        return {
            "available": False,
            "path": str(artifact),
            "size_bytes": None,
            "sha256": None,
            "expected_sha256": expected_sha256,
            "hash_matches": None,
        }
    digest = sha256_file(artifact)
    return {
        "available": True,
        "path": str(artifact),
        "size_bytes": artifact.stat().st_size,
        "sha256": digest,
        "expected_sha256": expected_sha256,
        "hash_matches": (
            digest.casefold() == expected_sha256.casefold()
            if expected_sha256 is not None
            else None
        ),
    }


def _safe_uri(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    if _URI_CREDENTIAL_PATTERN.search(value):
        parsed = urlparse(value)
        host = parsed.hostname or "[redacted-host]"
        if parsed.port:
            host += f":{parsed.port}"
        return parsed._replace(netloc=host, query="", fragment="").geturl()
    return value.split("?", 1)[0].split("#", 1)[0]


def _metadata_is_safe(key: Any, value: Any) -> bool:
    key_text = str(key).casefold()
    if any(part in key_text for part in _BLOCKED_KEY_PARTS):
        return False
    if key_text in {"mlflow.user", "mlflow.source.name", "mlflow.source.git.diff"}:
        return False
    if isinstance(value, str):
        if len(value) > 500 or "\n" in value or "\r" in value:
            return False
        if _EMAIL_PATTERN.search(value) or _URI_CREDENTIAL_PATTERN.search(value):
            return False
    return isinstance(value, (str, int, float, bool)) or value is None


def _safe_mapping(values: Mapping[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in values.items():
        if not _metadata_is_safe(key, value):
            continue
        if isinstance(value, float) and not math.isfinite(value):
            continue
        safe[str(key)] = value
    return dict(sorted(safe.items()))


def discover_experiments(client: Any) -> list[dict[str, Any]]:
    """Discover active experiments and run counts using a read-only client."""
    experiments: list[dict[str, Any]] = []
    for experiment in client.search_experiments():
        runs = client.search_runs([experiment.experiment_id], max_results=1000)
        experiments.append(
            {
                "experiment_id": str(experiment.experiment_id),
                "name": str(experiment.name),
                "lifecycle_stage": getattr(experiment, "lifecycle_stage", None),
                "run_count": len(runs),
            }
        )
    return sorted(experiments, key=lambda item: (item["name"], item["experiment_id"]))


def extract_run_metadata(client: Any, run_id: str) -> dict[str, Any]:
    """Extract safe run metadata, omitting raw-text and secret-like fields."""
    run = client.get_run(run_id)
    info = run.info
    data = run.data
    experiment = client.get_experiment(str(info.experiment_id))
    metrics: dict[str, float] = {}
    invalid_metrics: list[str] = []
    for key, value in data.metrics.items():
        try:
            metric = float(value)
        except (TypeError, ValueError):
            invalid_metrics.append(str(key))
            continue
        if math.isfinite(metric):
            metrics[str(key)] = metric
        else:
            invalid_metrics.append(str(key))
    return {
        "run_id": str(info.run_id),
        "experiment_id": str(info.experiment_id),
        "experiment_name": str(experiment.name),
        "start_time_ms": getattr(info, "start_time", None),
        "end_time_ms": getattr(info, "end_time", None),
        "status": str(info.status),
        "artifact_uri": _safe_uri(getattr(info, "artifact_uri", None)),
        "params": _safe_mapping(data.params),
        "metrics": dict(sorted(metrics.items())),
        "invalid_metric_names": sorted(invalid_metrics),
        "tags": _safe_mapping(data.tags),
    }


def _model_metadata(path: Path) -> dict[str, Any]:
    if path.name != "MLmodel":
        return {}
    try:
        import yaml

        metadata = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:  # metadata parsing is reported without file contents
        return {"metadata_error_type": type(exc).__name__}
    sklearn_flavor = metadata.get("flavors", {}).get("sklearn", {})
    signature = metadata.get("signature")
    inputs = signature.get("inputs") if isinstance(signature, Mapping) else None
    input_fields: list[str] = []
    if isinstance(inputs, list):
        input_fields = [
            str(field.get("name"))
            for field in inputs
            if isinstance(field, Mapping) and isinstance(field.get("name"), str)
        ]
    elif isinstance(inputs, str):
        # MLflow may store a JSON schema string; expose only schema field names.
        try:
            schema = json.loads(inputs)
            input_fields = [
                str(field["name"])
                for field in schema.get("inputs", [])
                if isinstance(field, Mapping) and isinstance(field.get("name"), str)
            ]
        except (TypeError, ValueError):
            input_fields = []
    return {
        "serialization_format": sklearn_flavor.get("serialization_format"),
        "python_version": metadata.get("python_version"),
        "sklearn_version": sklearn_flavor.get("sklearn_version"),
        "signature_available": isinstance(signature, Mapping),
        "signature_input_fields": tuple(input_fields),
    }


def _artifact_record(path: str, local_path: Path, reported_size: int | None = None) -> ArtifactRecord:
    metadata = _model_metadata(local_path)
    example_name = local_path.name.casefold() in {
        "input_example.json",
        "serving_input_example.json",
    }
    return ArtifactRecord(
        path=path if _SAFE_ARTIFACT_PATH.fullmatch(path) else "[redacted path]",
        available=local_path.is_file(),
        size_bytes=local_path.stat().st_size if local_path.is_file() else reported_size,
        sha256=sha256_file(local_path) if local_path.is_file() else None,
        serialization_format=metadata.get("serialization_format"),
        python_version=metadata.get("python_version"),
        sklearn_version=metadata.get("sklearn_version"),
        signature_available=metadata.get("signature_available"),
        signature_input_fields=metadata.get("signature_input_fields", ()),
        input_example_available=example_name,
    )


def inventory_run_artifacts(client: Any, run_id: str) -> list[dict[str, Any]]:
    """List and hash run artifacts through MLflow's read-only download API."""
    records: list[ArtifactRecord] = []
    pending = [""]
    try:
        with tempfile.TemporaryDirectory(prefix="acss-mlflow-recovery-") as temp_dir:
            while pending:
                parent = pending.pop()
                for item in client.list_artifacts(run_id, parent):
                    if item.is_dir:
                        pending.append(item.path)
                        continue
                    try:
                        downloaded = Path(
                            client.download_artifacts(run_id, item.path, temp_dir)
                        )
                        if not downloaded.is_file():
                            raise FileNotFoundError
                        records.append(_artifact_record(item.path, downloaded, item.file_size))
                    except Exception as exc:
                        records.append(
                            ArtifactRecord(
                                path=(item.path if _SAFE_ARTIFACT_PATH.fullmatch(item.path) else "[redacted path]"),
                                available=False,
                                size_bytes=getattr(item, "file_size", None),
                                error_type=type(exc).__name__,
                            )
                        )
    except Exception as exc:
        return [
            asdict(
                ArtifactRecord(
                    path="[artifact inventory unavailable]",
                    available=False,
                    error_type=type(exc).__name__,
                )
            )
        ]
    return [asdict(record) for record in sorted(records, key=lambda record: record.path)]


def local_artifact_root(artifact_uri: str) -> Path | None:
    """Return a local filesystem path for a file:// artifact URI."""
    parsed = urlparse(artifact_uri)
    if parsed.scheme.casefold() != "file":
        return None
    raw_path = unquote(parsed.path)
    if re.match(r"^/[A-Za-z]:/", raw_path):
        raw_path = raw_path[1:]
    if parsed.netloc and parsed.netloc not in {"", "localhost"}:
        raw_path = f"//{parsed.netloc}{raw_path}"
    return Path(raw_path)


def inventory_local_artifacts(root: str | Path) -> list[dict[str, Any]]:
    """Hash a local artifact tree without reading or emitting file contents."""
    directory = Path(root)
    if not directory.is_dir():
        return [
            asdict(
                ArtifactRecord(
                    path="[artifact root]", available=False, error_type="FileNotFoundError"
                )
            )
        ]
    records = []
    for file_path in sorted(path for path in directory.rglob("*") if path.is_file()):
        relative = file_path.relative_to(directory).as_posix()
        records.append(_artifact_record(relative, file_path))
    return [asdict(record) for record in records]


def inspect_sqlite_store_readonly(
    database_path: str | Path, *, run_ids: Iterable[str] | None = None
) -> dict[str, Any]:
    """Read an MLflow SQLite store with SQLite URI ``mode=ro``; never migrate it."""
    database = Path(database_path).resolve()
    if not database.is_file():
        return {"available": False, "database_path": str(database), "runs": []}
    connection = sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if not {"runs", "experiments"}.issubset(tables):
            raise RecoveryInspectionError("SQLite file is not a supported MLflow store")
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(runs)")
        }
        run_id_column = "run_uuid" if "run_uuid" in columns else "run_id"
        requested = set(run_ids) if run_ids is not None else None
        query = (
            "SELECT r.*, e.name AS experiment_name FROM runs r "
            "JOIN experiments e ON e.experiment_id=r.experiment_id "
            "ORDER BY r.start_time"
        )
        runs = []
        for row in connection.execute(query):
            run_id = str(row[run_id_column])
            if requested is not None and run_id not in requested:
                continue
            def rows_for(table: str, key: str = "key") -> dict[str, Any]:
                if table not in tables:
                    return {}
                return {
                    str(item[key]): item["value"]
                    for item in connection.execute(
                        f"SELECT {key}, value FROM {table} WHERE run_uuid=?", (run_id,)
                    )
                    if _metadata_is_safe(item[key], item["value"])
                }

            raw_metrics = rows_for("metrics")
            metrics: dict[str, float] = {}
            invalid_metrics: list[str] = []
            for key, value in raw_metrics.items():
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    invalid_metrics.append(key)
                    continue
                if math.isfinite(numeric):
                    metrics[key] = numeric
                else:
                    invalid_metrics.append(key)
            runs.append(
                {
                    "run_id": run_id,
                    "experiment_id": str(row["experiment_id"]),
                    "experiment_name": str(row["experiment_name"]),
                    "name": str(row["name"]),
                    "start_time_ms": row["start_time"],
                    "end_time_ms": row["end_time"],
                    "status": str(row["status"]),
                    "artifact_uri": _safe_uri(row["artifact_uri"]),
                    "params": _safe_mapping(rows_for("params")),
                    "metrics": dict(sorted(metrics.items())),
                    "invalid_metric_names": sorted(invalid_metrics),
                    "tags": _safe_mapping(rows_for("tags")),
                }
            )
        experiments = [
            {"experiment_id": str(row[0]), "name": str(row[1])}
            for row in connection.execute(
                "SELECT experiment_id, name FROM experiments ORDER BY name"
            )
        ]
        registry_versions: list[dict[str, Any]] = []
        if "model_versions" in tables:
            version_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(model_versions)")
            }
            selected = [
                name
                for name in (
                    "name", "version", "current_stage", "source", "run_id", "status", "storage_location"
                )
                if name in version_columns
            ]
            if selected:
                registry_versions = [
                    dict(row)
                    for row in connection.execute(
                        "SELECT " + ",".join(selected) + " FROM model_versions ORDER BY name,version"
                    )
                ]
        aliases: list[dict[str, Any]] = []
        if "registered_model_aliases" in tables:
            aliases = [
                dict(row)
                for row in connection.execute(
                    "SELECT alias,version,name FROM registered_model_aliases ORDER BY name,alias"
                )
            ]
        return {
            "available": True,
            "database_path": str(database),
            "experiments": experiments,
            "runs": runs,
            "registry_versions": registry_versions,
            "aliases": aliases,
            "read_only": True,
        }
    finally:
        connection.close()


def inspect_registry(client: Any) -> dict[str, Any]:
    """Inspect model names, versions and aliases without changing Registry state."""
    models: list[dict[str, Any]] = []
    for model in client.search_registered_models():
        name = str(model.name)
        escaped_name = name.replace("\\", "\\\\").replace("'", "\\'")
        versions = []
        for version in client.search_model_versions(f"name='{escaped_name}'"):
            versions.append(
                {
                    "version": str(version.version),
                    "status": str(version.status),
                    "run_id": getattr(version, "run_id", None),
                    "source": _safe_uri(getattr(version, "source", None)),
                    "aliases": sorted(str(alias) for alias in getattr(version, "aliases", [])),
                    "signature_available": bool(getattr(version, "signature", None)),
                }
            )
        models.append({"name": name, "versions": versions})
    return {"models": sorted(models, key=lambda item: item["name"]), "read_only": True}


def load_trusted_skops(
    path: str | Path,
    *,
    expected_sha256: str,
    expected_untrusted_types: Sequence[str],
) -> tuple[Any, dict[str, Any]]:
    """Load a skops artifact only after exact hash and type-policy validation."""
    artifact = Path(path)
    verification = verify_file_hash(artifact, expected_sha256)
    if not verification["available"]:
        raise SkopsArtifactError("skops artifact is missing")
    if not verification["hash_matches"]:
        raise SkopsArtifactError("skops artifact SHA-256 does not match the recorded value")
    try:
        from skops import io as sio

        untrusted = sio.get_untrusted_types(file=str(artifact))
    except Exception as exc:
        raise SkopsArtifactError(
            f"skops type inspection failed ({type(exc).__name__})"
        ) from None
    expected = set(expected_untrusted_types)
    observed = set(untrusted)
    if observed != expected:
        unexpected = sorted(observed - expected)
        missing = sorted(expected - observed)
        raise SkopsArtifactError(
            "skops trust policy mismatch; "
            f"unexpected_types={unexpected}; missing_expected_types={missing}"
        )
    try:
        model = sio.load(file=str(artifact), trusted=list(expected_untrusted_types))
    except Exception as exc:
        raise SkopsArtifactError(
            f"trusted skops loading failed ({type(exc).__name__})"
        ) from None
    return model, {
        "sha256": verification["sha256"],
        "size_bytes": verification["size_bytes"],
        "untrusted_types": sorted(observed),
        "trusted_type_policy_match": True,
    }


def validate_prediction_contract(
    model: Any,
    inputs: Sequence[str],
    *,
    expected_labels: Sequence[str],
    require_probabilities: bool = False,
) -> dict[str, Any]:
    """Check shape, labels, probability invariants and deterministic inference."""
    if not inputs or any(not isinstance(item, str) or not item.strip() for item in inputs):
        raise ValueError("synthetic inference inputs must be non-empty strings")
    if not callable(getattr(model, "predict", None)):
        raise RecoveryInspectionError("model does not expose predict")
    labels = tuple(str(label) for label in expected_labels)
    predicted = list(model.predict(list(inputs)))
    repeated = list(model.predict(list(inputs)))
    if len(predicted) != len(inputs) or len(repeated) != len(inputs):
        raise RecoveryInspectionError("prediction output shape does not match input count")
    if any(str(label) not in labels for label in predicted):
        raise RecoveryInspectionError("prediction contains a label outside the contract")
    deterministic = [str(value) for value in predicted] == [str(value) for value in repeated]
    if not deterministic:
        raise RecoveryInspectionError("repeated predictions are not deterministic")
    class_order = tuple(str(value) for value in getattr(model, "classes_", ()))
    if class_order and class_order != labels:
        raise RecoveryInspectionError("model class order differs from the label contract")
    probability_available = callable(getattr(model, "predict_proba", None))
    if require_probabilities and not probability_available:
        raise RecoveryInspectionError("model does not expose predict_proba")
    probability_validated = False
    if probability_available:
        first = model.predict_proba(list(inputs))
        second = model.predict_proba(list(inputs))
        try:
            rows = first.tolist()
            repeated_rows = second.tolist()
        except AttributeError:
            rows = first
            repeated_rows = second
        if len(rows) != len(inputs) or len(repeated_rows) != len(inputs):
            raise RecoveryInspectionError("probability output shape does not match input count")
        if any(len(row) != len(labels) for row in rows):
            raise RecoveryInspectionError("probability class dimension differs from label contract")
        for row in rows:
            if any(not math.isfinite(float(value)) or not 0 <= float(value) <= 1 for value in row):
                raise RecoveryInspectionError("probabilities must be finite values in [0, 1]")
            if not math.isclose(sum(float(value) for value in row), 1.0, rel_tol=1e-6, abs_tol=1e-6):
                raise RecoveryInspectionError("probability rows must sum to one")
        flat_first = [float(value) for row in rows for value in row]
        flat_second = [float(value) for row in repeated_rows for value in row]
        if len(flat_first) != len(flat_second) or any(
            not math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9)
            for left, right in zip(flat_first, flat_second)
        ):
            raise RecoveryInspectionError("repeated probabilities are not deterministic")
        probability_validated = True
    return {
        "valid": True,
        "input_count": len(inputs),
        "predictions_deterministic": deterministic,
        "class_order": list(class_order or labels),
        "probabilities_available": probability_available,
        "probabilities_validated": probability_validated,
    }


def compare_candidates(candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize evidence for comparison while preserving missing values."""
    normalized = []
    for candidate in candidates:
        item = dict(candidate)
        for key in ("validation_metrics", "test_metrics", "calibration_metrics"):
            if key in item and isinstance(item[key], Mapping):
                item[key] = dict(item[key])
        normalized.append(item)
    return normalized


def write_json_report(
    path: str | Path, report: Mapping[str, Any], *, overwrite: bool = False
) -> None:
    """Create a machine-readable report without overwriting an existing file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    with destination.open(mode, encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
