"""Load and validate the prepared multilingual ticket classification splits."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "splits" / "multilingual_type"
EXPECTED_LABELS = frozenset({"Incident", "Request", "Problem", "Change"})
REQUIRED_COLUMNS = frozenset({"ticket_id", "ticket_text", "type"})
CSV_NULL_TOKEN = "__ACSS_NULL_V1__"
CSV_ESCAPE_PREFIX = "__ACSS_ESC_V1__"
CLASSIFICATION_SPLIT_MANIFEST_VERSION = "acss-classification-split-manifest-v3"
SPLIT_NAMES = ("train", "validation", "test")
_SHA256_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")


def _is_non_negative_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_generated_manifest_schema(manifest: Mapping[str, object]) -> None:
    """Validate the required v3 manifest schema before trusting its metadata."""
    required_fields = {
        "manifest_schema_version", "split_names", "split_columns", "dataset_name",
        "dataset_source", "dataset_version", "input_dataset_fingerprint",
        "training_data_fingerprint", "split_fingerprint", "fingerprint_algorithm",
        "split_configuration", "duplicate_text_count", "conflicting_duplicate_text_count",
        "row_counts", "class_distributions", "language_distributions",
        "minimum_metadata_count", "generation_timestamp_utc", "runtime",
        "code_provenance", "split_csv_sha256", "manifest_integrity_sha256",
    }
    if required_fields - manifest.keys():
        raise ValueError("generated split manifest is missing required fields")
    if manifest["split_names"] != list(SPLIT_NAMES):
        raise ValueError("generated split manifest has invalid split names")
    columns = manifest["split_columns"]
    if (
        not isinstance(columns, list)
        or any(not isinstance(column, str) for column in columns)
        or columns != sorted(set(columns))
        or not REQUIRED_COLUMNS.issubset(columns)
    ):
        raise ValueError("generated split manifest has invalid schema columns")

    def identifier(value: object, *, optional: bool = False) -> bool:
        if value is None:
            return optional
        return (
            isinstance(value, str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", value) is not None
        )

    if not identifier(manifest["dataset_name"]):
        raise ValueError("generated split manifest has invalid dataset name")
    if not identifier(manifest["dataset_source"], optional=True) or not identifier(
        manifest["dataset_version"], optional=True
    ):
        raise ValueError("generated split manifest provenance is invalid")
    for name in (
        "input_dataset_fingerprint", "training_data_fingerprint", "split_fingerprint"
    ):
        if not isinstance(manifest[name], str) or not _SHA256_PATTERN.fullmatch(manifest[name]):
            raise ValueError("generated split manifest has invalid content fingerprints")
    if manifest["fingerprint_algorithm"] != (
        "sha256; typed canonical JSON; codepoint-exact Unicode"
    ):
        raise ValueError("generated split manifest has unsupported fingerprint algorithm")

    config = manifest["split_configuration"]
    config_fields = {
        "train_ratio", "validation_ratio", "test_ratio", "random_seed", "stratify_by",
        "duplicate_policy", "on_stratification_failure", "minimum_metadata_count",
        "language_allowlist_policy", "actual_stratification",
    }
    if not isinstance(config, dict) or config_fields - config.keys():
        raise ValueError("generated split manifest has invalid split configuration")
    ratios = [config[name] for name in ("train_ratio", "validation_ratio", "test_ratio")]
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        for value in ratios
    ) or not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("generated split manifest has invalid split ratios")
    if not _is_non_negative_integer(config["random_seed"]):
        raise ValueError("generated split manifest has invalid random seed")
    if not isinstance(config["stratify_by"], str) or config["stratify_by"] not in {"type", "none"}:
        raise ValueError("generated split manifest has invalid stratification configuration")
    if not isinstance(config["duplicate_policy"], str) or config["duplicate_policy"] not in {"reject", "remove", "report"}:
        raise ValueError("generated split manifest has invalid duplicate policy")
    if not isinstance(config["on_stratification_failure"], str) or config["on_stratification_failure"] not in {"error", "unstratified"}:
        raise ValueError("generated split manifest has invalid stratification fallback")
    if not isinstance(config["language_allowlist_policy"], str) or config["language_allowlist_policy"] not in {"configured", "syntax_only"}:
        raise ValueError("generated split manifest has invalid language policy")
    valid_strategies = {
        "type_class_aware_min_cost_flow_l1", "none",
        "none_explicit_fallback_after_infeasible_class_aware_allocation",
    }
    if not isinstance(config["actual_stratification"], str) or config["actual_stratification"] not in valid_strategies:
        raise ValueError("generated split manifest has invalid actual stratification")
    if config["stratify_by"] == "none" and config["actual_stratification"] != "none":
        raise ValueError("generated split manifest stratification metadata is inconsistent")
    if config["stratify_by"] == "type" and config["actual_stratification"] == "none":
        raise ValueError("generated split manifest stratification metadata is inconsistent")
    if (
        config["actual_stratification"]
        == "none_explicit_fallback_after_infeasible_class_aware_allocation"
        and config["on_stratification_failure"] != "unstratified"
    ):
        raise ValueError("generated split manifest fallback metadata is inconsistent")
    minimum_count = manifest["minimum_metadata_count"]
    if not isinstance(minimum_count, int) or isinstance(minimum_count, bool) or minimum_count < 1:
        raise ValueError("generated split manifest has invalid suppression configuration")
    if (
        not isinstance(config["minimum_metadata_count"], int)
        or isinstance(config["minimum_metadata_count"], bool)
        or config["minimum_metadata_count"] != minimum_count
    ):
        raise ValueError("generated split manifest suppression configuration is inconsistent")

    row_counts = manifest["row_counts"]
    if (
        not isinstance(row_counts, dict)
        or set(row_counts) != set(SPLIT_NAMES)
        or any(not isinstance(value, int) or isinstance(value, bool) or value < 1
               for value in row_counts.values())
    ):
        raise ValueError("generated split manifest has invalid row counts")

    def validate_distributions(value: object, *, optional: bool = False) -> bool:
        if value is None:
            return optional
        return (
            isinstance(value, dict)
            and set(value) == set(SPLIT_NAMES)
            and all(
                isinstance(distribution, dict)
                and all(
                    isinstance(key, str) and _is_non_negative_integer(count)
                    for key, count in distribution.items()
                )
                for distribution in value.values()
            )
        )

    if not validate_distributions(manifest["class_distributions"]):
        raise ValueError("generated split manifest has invalid class summaries")
    if not validate_distributions(manifest["language_distributions"], optional=True):
        raise ValueError("generated split manifest has invalid language summaries")
    if any(
        sum(manifest["class_distributions"][name].values()) != row_counts[name]
        for name in SPLIT_NAMES
    ) or (
        manifest["language_distributions"] is not None
        and any(
            sum(manifest["language_distributions"][name].values()) != row_counts[name]
            for name in SPLIT_NAMES
        )
    ):
        raise ValueError("generated split manifest summaries are inconsistent with row counts")
    for field_name in ("duplicate_text_count", "conflicting_duplicate_text_count"):
        if not _is_non_negative_integer(manifest[field_name]):
            raise ValueError("generated split manifest has invalid duplicate counts")
    try:
        timestamp = datetime.fromisoformat(str(manifest["generation_timestamp_utc"]))
    except (TypeError, ValueError):
        raise ValueError("generated split manifest has invalid generation timestamp") from None
    if timestamp.tzinfo is None or timestamp.utcoffset() != timedelta(0):
        raise ValueError("generated split manifest timestamp must be UTC")

    runtime = manifest["runtime"]
    runtime_fields = {"python_version", "pandas_version", "numpy_version", "scikit_learn_version"}
    if not isinstance(runtime, dict) or runtime_fields - runtime.keys() or any(
        not isinstance(runtime[name], str) or not runtime[name] for name in runtime_fields
    ):
        raise ValueError("generated split manifest has invalid runtime provenance")
    code = manifest["code_provenance"]
    code_fields = {
        "code_version", "code_state", "working_tree_fingerprint", "fingerprint_complete",
        "fingerprint_scope", "fingerprint_status", "untracked_source_files_included",
    }
    if not isinstance(code, dict) or code_fields - code.keys():
        raise ValueError("generated split manifest has invalid code provenance")
    if any(not isinstance(code[name], str) or not code[name] for name in (
        "code_version", "code_state", "fingerprint_scope", "fingerprint_status"
    )) or not isinstance(code["fingerprint_complete"], bool):
        raise ValueError("generated split manifest has invalid code provenance")
    code_fingerprint = code["working_tree_fingerprint"]
    if code_fingerprint is not None and (
        not isinstance(code_fingerprint, str) or not _SHA256_PATTERN.fullmatch(code_fingerprint)
    ):
        raise ValueError("generated split manifest has invalid code fingerprint")
    untracked_count = code["untracked_source_files_included"]
    if untracked_count is not None and not _is_non_negative_integer(untracked_count):
        raise ValueError("generated split manifest has invalid untracked file count")


def _manifest_integrity_sha256(manifest: Mapping[str, object]) -> str:
    payload = {key: value for key, value in manifest.items() if key != "manifest_integrity_sha256"}
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _decode_csv_cell(value: str) -> str | None:
    if value == CSV_NULL_TOKEN:
        return None
    if value.startswith(CSV_ESCAPE_PREFIX):
        return value[len(CSV_ESCAPE_PREFIX):]
    return value


def _encode_csv_cell(value: object) -> str:
    if pd.isna(value):
        return CSV_NULL_TOKEN
    text = value if isinstance(value, str) else str(value)
    if text == CSV_NULL_TOKEN or text.startswith(CSV_ESCAPE_PREFIX):
        return CSV_ESCAPE_PREFIX + text
    return text


def read_classification_csv(path: str | Path) -> pd.DataFrame:
    """Read the ACSS split CSV contract without pandas' implicit NA coercions.

    The reserved null token represents a missing cell. Empty strings and strings
    such as ``NA`` and ``NULL`` remain literal text. Escape-prefixed values are
    unescaped exactly once.
    """
    frame = pd.read_csv(path, dtype="string", keep_default_na=False, encoding="utf-8")
    for column in frame.columns:
        frame[column] = frame[column].map(_decode_csv_cell).astype("string")
    return frame


def _read_classification_csv_bytes(payload: bytes) -> pd.DataFrame:
    from io import BytesIO

    frame = pd.read_csv(
        BytesIO(payload), dtype="string", keep_default_na=False, encoding="utf-8"
    )
    for column in frame.columns:
        frame[column] = frame[column].map(_decode_csv_cell).astype("string")
    return frame


def write_classification_csv(frame: pd.DataFrame, path: str | Path) -> None:
    """Write a split CSV with explicit null and reserved-token escaping."""
    encoded = frame.copy()
    for column in encoded.columns:
        encoded[column] = encoded[column].map(_encode_csv_cell)
    encoded.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


@dataclass(frozen=True)
class TextClassificationSplit:
    """Text and target values ready for a scikit-learn estimator."""

    texts: tuple[str, ...]
    labels: tuple[str, ...]
    metadata: Mapping[str, tuple[str | None, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class ClassificationSplits:
    """Validated train, validation, and test partitions."""

    train: TextClassificationSplit
    validation: TextClassificationSplit
    test: TextClassificationSplit


@dataclass(frozen=True)
class _LoadedSplit:
    """Validated public split plus private values used for leakage checks."""

    data: TextClassificationSplit
    ticket_ids: frozenset[str]
    ticket_texts: frozenset[str]
    frame: pd.DataFrame


def _load_split(
    path: Path,
    split_name: str,
    *,
    serialized_csv: bytes | None = None,
    expected_labels: frozenset[str] | None = EXPECTED_LABELS,
) -> _LoadedSplit:
    if not path.is_file():
        raise FileNotFoundError(f"{split_name} split file not found: {path}")

    try:
        frame = (
            read_classification_csv(path)
            if serialized_csv is None
            else _read_classification_csv_bytes(serialized_csv)
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError):
        raise ValueError(f"Could not read {split_name} split as a valid CSV") from None

    if frame.empty:
        raise ValueError(f"{split_name} split must not be empty")

    missing_columns = REQUIRED_COLUMNS - set(frame.columns)
    if missing_columns:
        names = ", ".join(sorted(missing_columns))
        raise ValueError(f"{split_name} split is missing required columns: {names}")

    required_with_id = REQUIRED_COLUMNS
    missing_values = frame[list(required_with_id)].isna().sum()
    missing_columns_with_values = missing_values[missing_values.gt(0)]
    if not missing_columns_with_values.empty:
        details = ", ".join(
            f"{column} ({int(count)})"
            for column, count in missing_columns_with_values.items()
        )
        raise ValueError(f"{split_name} split contains missing values: {details}")

    blank_text_count = int(frame["ticket_text"].str.strip().eq("").sum())
    blank_label_count = int(frame["type"].str.strip().eq("").sum())
    blank_id_count = int(frame["ticket_id"].eq("").sum())
    if blank_text_count or blank_label_count or blank_id_count:
        raise ValueError(
            f"{split_name} split contains {blank_text_count} blank texts and "
            f"{blank_label_count} blank labels and {blank_id_count} empty IDs"
        )

    if frame["ticket_id"].ne(frame["ticket_id"].str.strip()).any():
        raise ValueError(f"{split_name} split contains IDs with surrounding whitespace")

    duplicate_ids = int(frame["ticket_id"].duplicated().sum())
    if duplicate_ids:
        raise ValueError(f"{split_name} split contains {duplicate_ids} duplicate IDs")

    observed_labels = set(frame["type"].astype(str))
    unknown_labels = observed_labels - EXPECTED_LABELS
    missing_labels = (expected_labels or frozenset()) - observed_labels
    if unknown_labels or missing_labels:
        problems = []
        if unknown_labels:
            problems.append(f"unknown labels: {', '.join(sorted(unknown_labels))}")
        if missing_labels:
            problems.append(f"missing labels: {', '.join(sorted(missing_labels))}")
        raise ValueError(f"{split_name} split has invalid labels ({'; '.join(problems)})")

    texts = tuple(frame["ticket_text"].astype(str))
    metadata = {
        column: tuple(None if pd.isna(value) else str(value) for value in frame[column])
        for column in frame.columns
        if column not in REQUIRED_COLUMNS
    }
    return _LoadedSplit(
        data=TextClassificationSplit(
            texts=texts,
            labels=tuple(frame["type"].astype(str)),
            metadata=metadata,
        ),
        ticket_ids=frozenset(frame["ticket_id"].astype(str)),
        ticket_texts=frozenset(texts),
        frame=frame,
    )


def _validate_loaded_splits(loaded: dict[str, _LoadedSplit]) -> None:
    for field_name in ("ticket_ids", "ticket_texts"):
        for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
            overlap_count = len(
                getattr(loaded[first], field_name) & getattr(loaded[second], field_name)
            )
            if overlap_count:
                value_name = "ticket IDs" if field_name == "ticket_ids" else "ticket texts"
                raise ValueError(
                    f"{first} and {second} splits share {overlap_count} {value_name}"
                )


def _classification_splits(loaded: dict[str, _LoadedSplit]) -> ClassificationSplits:
    return ClassificationSplits(
        train=loaded["train"].data,
        validation=loaded["validation"].data,
        test=loaded["test"].data,
    )


def load_classification_splits(
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> ClassificationSplits:
    """Load all multilingual-type splits from a configurable directory.

    Validation errors contain schema details only; ticket text and ticket IDs are
    never included in returned values, logs, or error messages.
    """
    split_dir = Path(data_dir).expanduser()
    loaded = {name: _load_split(split_dir / f"{name}.csv", name) for name in SPLIT_NAMES}
    _validate_loaded_splits(loaded)
    return _classification_splits(loaded)


def load_generated_classification_splits(
    data_dir: str | Path,
) -> ClassificationSplits:
    """Load and verify a split directory published by the Chapter 23 generator.

    ``load_classification_splits`` remains the explicit legacy-compatible loader
    and does not claim manifest verification. Use this function when publication
    provenance and integrity are required.
    """
    split_dir = Path(data_dir).expanduser()
    manifest_path = split_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("generated split manifest is missing or invalid") from None
    if not isinstance(manifest, dict):
        raise ValueError("generated split manifest has an invalid structure")
    if manifest.get("manifest_schema_version") != CLASSIFICATION_SPLIT_MANIFEST_VERSION:
        raise ValueError("generated split manifest version is unsupported")
    if manifest.get("split_names") != list(SPLIT_NAMES):
        raise ValueError("generated split manifest has invalid split names")
    manifest_integrity = manifest.get("manifest_integrity_sha256")
    if (
        not isinstance(manifest_integrity, str)
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", manifest_integrity)
        or manifest_integrity != _manifest_integrity_sha256(manifest)
    ):
        raise ValueError("generated split manifest integrity validation failed")
    _validate_generated_manifest_schema(manifest)

    expected_entries = {"manifest.json", *(f"{name}.csv" for name in SPLIT_NAMES)}
    try:
        actual_entries = {entry.name for entry in split_dir.iterdir()}
    except OSError:
        raise ValueError("generated split publication is incomplete") from None
    if expected_entries - actual_entries:
        raise ValueError("generated split publication is incomplete")
    if actual_entries - expected_entries:
        raise ValueError("generated split directory contains unmanifested files")
    if any(not (split_dir / name).is_file() for name in expected_entries):
        raise ValueError("generated split publication is incomplete")

    for fingerprint_name in (
        "input_dataset_fingerprint",
        "training_data_fingerprint",
        "split_fingerprint",
    ):
        fingerprint = manifest.get(fingerprint_name)
        if not isinstance(fingerprint, str) or not re.fullmatch(
            r"sha256:[0-9a-f]{64}", fingerprint
        ):
            raise ValueError("generated split manifest has invalid content fingerprints")

    expected_hashes = manifest.get("split_csv_sha256")
    if not isinstance(expected_hashes, dict) or set(expected_hashes) != {
        f"{name}.csv" for name in SPLIT_NAMES
    }:
        raise ValueError("generated split manifest has invalid file fingerprints")
    file_payloads: dict[str, bytes] = {}
    actual_hashes: dict[str, str] = {}
    for name in SPLIT_NAMES:
        filename = f"{name}.csv"
        try:
            payload = (split_dir / filename).read_bytes()
        except OSError:
            raise ValueError("generated split publication is incomplete") from None
        digest = f"sha256:{hashlib.sha256(payload).hexdigest()}"
        if not isinstance(expected_hashes[filename], str) or not re.fullmatch(
            r"sha256:[0-9a-f]{64}", expected_hashes[filename]
        ):
            raise ValueError("generated split manifest has invalid file fingerprints")
        file_payloads[filename] = payload
        actual_hashes[filename] = digest
    if actual_hashes != expected_hashes:
        raise ValueError("generated split file fingerprint validation failed")

    try:
        loaded = {
            name: _load_split(
                split_dir / f"{name}.csv", name,
                serialized_csv=file_payloads[f"{name}.csv"],
                    expected_labels=None,
            )
            for name in SPLIT_NAMES
        }
    except (OSError, TypeError, ValueError):
        raise ValueError("generated split content failed validation") from None
    all_labels = set().union(
        *(set(loaded[name].frame["type"].astype(str)) for name in SPLIT_NAMES)
    )
    if all_labels != EXPECTED_LABELS:
        raise ValueError("generated split label vocabulary does not match the manifest contract")
    _validate_loaded_splits(loaded)

    frames = {name: loaded[name].frame for name in SPLIT_NAMES}
    expected_columns = manifest.get("split_columns")
    actual_columns = sorted(frames["train"].columns)
    if (
        not isinstance(expected_columns, list)
        or expected_columns != actual_columns
        or any(sorted(frames[name].columns) != actual_columns for name in SPLIT_NAMES)
        or not REQUIRED_COLUMNS.issubset(actual_columns)
    ):
        raise ValueError("generated split schema does not match its manifest")
    row_counts = manifest.get("row_counts")
    actual_row_counts = {name: len(frames[name]) for name in SPLIT_NAMES}
    if (
        not isinstance(row_counts, dict)
        or set(row_counts) != set(SPLIT_NAMES)
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in row_counts.values()
        )
        or row_counts != actual_row_counts
    ):
        raise ValueError("generated split row counts do not match its manifest")

    source = manifest.get("dataset_source") or manifest.get("dataset_name")
    version = manifest.get("dataset_version") or "unspecified"
    split_configuration = manifest["split_configuration"]
    if not isinstance(source, str) or not isinstance(version, str):
        raise ValueError("generated split manifest provenance is invalid")
    try:
        # Local import avoids a module cycle: splitting already imports this loader.
        from ai_engine.classification.splitting import (
            _allocate_counts,
            _distribution,
            _manifest_split_fingerprint,
            _suppress_small_counts,
            _train_only_fingerprint,
            validate_splits,
        )

        validation = validate_splits(frames)
        expected_counts = dict(zip(
            SPLIT_NAMES,
            _allocate_counts(
                sum(actual_row_counts.values()),
                (
                    split_configuration["train_ratio"],
                    split_configuration["validation_ratio"],
                    split_configuration["test_ratio"],
                ),
            ),
        ))
        if expected_counts != actual_row_counts:
            raise ValueError("manifest split ratios do not match the row counts")
        split_fingerprint = _manifest_split_fingerprint(
            frames, provenance=source, version=version
        )
        training_fingerprint = _train_only_fingerprint(
            frames["train"], provenance=source, version=version
        )
    except (KeyError, TypeError, ValueError):
        raise ValueError("generated split fingerprints could not be validated") from None
    if manifest.get("split_fingerprint") != split_fingerprint:
        raise ValueError("generated split content fingerprint validation failed")
    if manifest.get("training_data_fingerprint") != training_fingerprint:
        raise ValueError("generated training fingerprint validation failed")
    minimum_count = manifest.get("minimum_metadata_count")
    if (
        isinstance(minimum_count, bool)
        or not isinstance(minimum_count, int)
        or minimum_count < 1
    ):
        raise ValueError("generated split manifest has invalid suppression configuration")
    actual_class_distributions = {
        name: _suppress_small_counts(
            _distribution(frames[name], "type"), minimum_count
        )
        for name in SPLIT_NAMES
    }
    if manifest.get("class_distributions") != actual_class_distributions:
        raise ValueError("generated split class summaries do not match the files")
    if all("language" in frames[name] for name in SPLIT_NAMES):
        actual_language_distributions = {
            name: _suppress_small_counts(
                _distribution(frames[name], "language"), minimum_count
            )
            for name in SPLIT_NAMES
        }
    else:
        actual_language_distributions = None
    if manifest.get("language_distributions") != actual_language_distributions:
        raise ValueError("generated split language summaries do not match the files")
    if validation.conflicting_duplicate_text_count:
        raise ValueError("generated split content contains conflicting duplicate text")
    return _classification_splits(loaded)
