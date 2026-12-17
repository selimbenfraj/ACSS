"""Train-only calibration for the selected Chapter 28 LinearSVC pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ai_engine.classification.data import (
    CLASSIFICATION_SPLIT_MANIFEST_VERSION,
    REQUIRED_COLUMNS,
    SPLIT_NAMES,
    TextClassificationSplit,
    _load_split,
    _manifest_integrity_sha256,
    _validate_generated_manifest_schema,
)
from ai_engine.classification.model_improvement import build_improvement_candidates
from ai_engine.classification.splitting import _train_only_fingerprint


CHAPTER28_CANDIDATE = "word_char_3_5"
DATASET_NAME = "multilingual-customer-support-tickets"
DATASET_SOURCE = "kaggle-tobiasbueck"
DATASET_VERSION = "8"
DATASET_PROVENANCE = "project-owner-approved-internal-academic-experiment"
TRUSTED_PII_TYPE = "ai_engine.classification.pii.anonymizer.PIIAnonymizer"
CALIBRATED_SKOPS_TRUSTED_TYPES = (
    TRUSTED_PII_TYPE,
    "sklearn.calibration._CalibratedClassifier",
    "sklearn.calibration._SigmoidCalibration",
    "sklearn.model_selection._split.StratifiedKFold",
)
CALIBRATION_METHOD = "sigmoid"
CALIBRATION_FOLDS = 5
CALIBRATION_SEED = 42
EXPECTED_TRAIN_ROWS = 2800
EXPECTED_VALIDATION_ROWS = 600
EXPECTED_TEST_ROWS = 600
EXPECTED_SPLIT_CONFIG = {
    "train_ratio": 0.70,
    "validation_ratio": 0.15,
    "test_ratio": 0.15,
    "random_seed": 42,
    "stratify_by": "type",
    "duplicate_policy": "reject",
    "on_stratification_failure": "error",
    "actual_stratification": "type_class_aware_min_cost_flow_l1",
}


@dataclass(frozen=True)
class VerifiedPartition:
    """One manifest-verified partition; only requested CSV bytes are read."""

    name: str
    data: TextClassificationSplit
    frame: pd.DataFrame
    manifest: dict[str, Any]


def load_verified_chapter33_partition(
    split_dir: str | Path, name: str
) -> VerifiedPartition:
    """Load train or validation without opening any other split CSV.

    The test file is deliberately not read by this function. The complete
    Chapter 23 strict loader is called by the execution script only after the
    model, calibration, validation diagnostics and skops artifact are frozen.
    """
    if name not in {"train", "validation"}:
        raise ValueError("Chapter 33 pre-test loading accepts train or validation only")
    directory = Path(split_dir).expanduser().resolve()
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        raise ValueError("Chapter 33 split manifest is missing or invalid") from None
    if not isinstance(manifest, dict):
        raise ValueError("Chapter 33 split manifest is invalid")
    if manifest.get("manifest_schema_version") != CLASSIFICATION_SPLIT_MANIFEST_VERSION:
        raise ValueError("Chapter 33 requires the Chapter 23 manifest v3")
    if manifest.get("split_names") != list(SPLIT_NAMES):
        raise ValueError("Chapter 33 split manifest has invalid partition names")
    if manifest.get("manifest_integrity_sha256") != _manifest_integrity_sha256(manifest):
        raise ValueError("Chapter 33 split manifest integrity validation failed")
    try:
        _validate_generated_manifest_schema(manifest)
    except (TypeError, ValueError):
        raise ValueError("Chapter 33 split manifest schema is invalid") from None

    if (
        manifest.get("dataset_name") != DATASET_NAME
        or manifest.get("dataset_source") != DATASET_SOURCE
        or str(manifest.get("dataset_version")) != DATASET_VERSION
    ):
        raise ValueError("Chapter 33 dataset provenance does not match the approved source")
    configuration = manifest.get("split_configuration")
    if not isinstance(configuration, dict) or any(
        configuration.get(key) != value for key, value in EXPECTED_SPLIT_CONFIG.items()
    ):
        raise ValueError("Chapter 33 split configuration does not match the approved protocol")
    rows = manifest.get("row_counts")
    if rows != {
        "train": EXPECTED_TRAIN_ROWS,
        "validation": EXPECTED_VALIDATION_ROWS,
        "test": EXPECTED_TEST_ROWS,
    }:
        raise ValueError("Chapter 33 training partition size does not match its manifest")
    expected_entries = {"manifest.json", *(f"{split}.csv" for split in SPLIT_NAMES)}
    try:
        if {entry.name for entry in directory.iterdir()} != expected_entries:
            raise ValueError("Chapter 33 split directory has unexpected or missing files")
    except OSError:
        raise ValueError("Chapter 33 split directory is unavailable") from None

    csv_path = directory / f"{name}.csv"
    try:
        csv_bytes = csv_path.read_bytes()
    except OSError:
        raise ValueError(f"Chapter 33 {name} partition is unavailable") from None
    expected_hash = manifest.get("split_csv_sha256", {}).get(f"{name}.csv")
    actual_hash = f"sha256:{hashlib.sha256(csv_bytes).hexdigest()}"
    if expected_hash != actual_hash:
        raise ValueError(f"Chapter 33 {name} partition hash does not match its manifest")
    try:
        loaded = _load_split(csv_path, name, serialized_csv=csv_bytes)
    except (OSError, TypeError, ValueError):
        raise ValueError(f"Chapter 33 {name} partition failed schema validation") from None
    frame = loaded.frame
    if not REQUIRED_COLUMNS.issubset(frame.columns):
        raise ValueError(f"Chapter 33 {name} partition is missing model columns")
    if sorted(frame.columns) != manifest.get("split_columns"):
        raise ValueError(f"Chapter 33 {name} partition schema does not match its manifest")
    if len(frame) != manifest["row_counts"][name]:
        raise ValueError(f"Chapter 33 {name} partition row count does not match its manifest")
    from ai_engine.classification.splitting import _distribution, _suppress_small_counts

    distribution = _suppress_small_counts(
        _distribution(frame, "type"), manifest["minimum_metadata_count"]
    )
    if manifest["class_distributions"][name] != distribution:
        raise ValueError(f"Chapter 33 {name} labels do not match manifest aggregates")
    if name == "train":
        if len(frame) != EXPECTED_TRAIN_ROWS:
            raise ValueError("Chapter 33 train row count does not match the frozen protocol")
        fingerprint = _train_only_fingerprint(
            frame,
            provenance=str(manifest["dataset_source"]),
            version=str(manifest["dataset_version"]),
        )
        if fingerprint != manifest.get("training_data_fingerprint"):
            raise ValueError("Chapter 33 training fingerprint does not match its manifest")
    return VerifiedPartition(name=name, data=loaded.data, frame=frame, manifest=manifest)


def build_chapter33_estimator() -> CalibratedClassifierCV:
    """Wrap all learned Chapter 28 preprocessing inside train-only CV folds."""
    base_pipeline: Pipeline = build_improvement_candidates()[CHAPTER28_CANDIDATE].model
    return CalibratedClassifierCV(
        estimator=base_pipeline,
        method=CALIBRATION_METHOD,
        cv=StratifiedKFold(
            n_splits=CALIBRATION_FOLDS,
            shuffle=True,
            random_state=CALIBRATION_SEED,
        ),
        ensemble=False,
    )
