"""Rebuild and locally track the Chapter 28 LinearSVC with train-only calibration.

The pre-test phase reads only the train and validation CSVs. The strict full
split loader opens the test CSV only after the model and skops artifact have
been frozen to disk. The run and Registry are confined to a new local store.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from importlib.metadata import version
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.metrics import log_loss
import skops.io as sio

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

DEFAULT_BASE = Path(r"D:\acss\ACSS-local-experiments\multilingual_tickets_v8")
DEFAULT_SPLIT_DIR = DEFAULT_BASE / "splits"
DEFAULT_CHAPTER28_DIR = DEFAULT_BASE / "model_improvement"
LABELS = ("Change", "Incident", "Problem", "Request")
PREPROCESSING_CONTRACT = "pii>features>linearsvc>calibrated_cv_sigmoid:v1"
CALIBRATION_STRATEGY = "stratified_kfold_oof:5:seed42:train_only"
REGISTRY_MODEL_NAME = "acss-classification-chapter33-calibrated-local"


def _json_write(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_code_provenance() -> dict[str, Any]:
    # The repository is intentionally not added to the user's global Git config.
    previous = {key: os.environ.get(key) for key in (
        "GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0", "GIT_CONFIG_VALUE_0"
    )}
    os.environ["GIT_CONFIG_COUNT"] = "1"
    os.environ["GIT_CONFIG_KEY_0"] = "safe.directory"
    os.environ["GIT_CONFIG_VALUE_0"] = str(REPOSITORY_ROOT)
    try:
        from ai_engine.classification.provenance import collect_code_provenance

        result = collect_code_provenance(REPOSITORY_ROOT)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return {
        "code_version": result.code_version,
        "code_state": result.code_state,
        "working_tree_fingerprint": result.working_tree_fingerprint,
        "fingerprint_complete": result.fingerprint_complete,
        "fingerprint_scope": result.fingerprint_scope,
        "fingerprint_status": result.fingerprint_status,
    }


def _metrics(labels: tuple[str, ...] | list[str], probabilities: np.ndarray) -> dict[str, Any]:
    from mlops.evaluation.classification_metrics import evaluate_classification

    if probabilities.shape != (len(labels), len(LABELS)):
        raise ValueError("Probability output dimensions do not match the label contract")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Probability output contains invalid values")
    if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0.0, atol=1e-6):
        raise ValueError("Probability rows do not sum to one")
    predictions = [LABELS[index] for index in probabilities.argmax(axis=1)]
    result = evaluate_classification(labels, predictions)
    encoded = np.zeros_like(probabilities)
    label_indexes = {label: index for index, label in enumerate(LABELS)}
    for row, label in enumerate(labels):
        encoded[row, label_indexes[label]] = 1.0
    confidences = probabilities.max(axis=1)
    correctness = np.asarray(predictions) == np.asarray(labels)
    bin_edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for bin_index in range(10):
        in_bin = (confidences > bin_edges[bin_index]) & (
            confidences <= bin_edges[bin_index + 1]
        )
        if in_bin.any():
            ece += float(in_bin.mean()) * abs(
                float(correctness[in_bin].mean()) - float(confidences[in_bin].mean())
            )
    result["calibration_diagnostics"] = {
        "multiclass_brier_score": float(np.mean(np.sum((probabilities - encoded) ** 2, axis=1))),
        "log_loss": float(log_loss(labels, probabilities, labels=list(LABELS))),
        "top_label_ece_10_equal_width_bins": ece,
        "interpretation": "descriptive_only; no calibration or model selection used these values",
    }
    return result


def _load_frozen_chapter28_config(chapter28_dir: Path) -> tuple[dict[str, Any], str]:
    from ai_engine.classification.calibration import CHAPTER28_CANDIDATE
    from ai_engine.classification.model_improvement import build_improvement_candidates

    try:
        saved = json.loads((chapter28_dir / "model_configuration.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("Chapter 28 selected configuration is missing or invalid") from None
    current = build_improvement_candidates()[CHAPTER28_CANDIDATE].configuration
    if saved != current:
        raise ValueError("Chapter 28 selected configuration does not match the checked-in candidate")
    return saved, CHAPTER28_CANDIDATE


def _check_pretest_split_contract(split_dir: Path) -> dict[str, Any]:
    """Check manifest metadata only; do not open any partition CSV here."""
    from ai_engine.classification.calibration import (
        DATASET_NAME,
        DATASET_SOURCE,
        DATASET_VERSION,
        EXPECTED_SPLIT_CONFIG,
        EXPECTED_TRAIN_ROWS,
    )
    from ai_engine.classification.data import (
        CLASSIFICATION_SPLIT_MANIFEST_VERSION,
        SPLIT_NAMES,
        _manifest_integrity_sha256,
        _validate_generated_manifest_schema,
    )

    try:
        manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("Chapter 23 split manifest is missing or invalid") from None
    if not isinstance(manifest, dict):
        raise ValueError("Chapter 23 split manifest is invalid")
    _validate_generated_manifest_schema(manifest)
    if (
        manifest.get("manifest_schema_version") != CLASSIFICATION_SPLIT_MANIFEST_VERSION
        or manifest.get("split_names") != list(SPLIT_NAMES)
        or manifest.get("manifest_integrity_sha256") != _manifest_integrity_sha256(manifest)
    ):
        raise ValueError("Chapter 23 split manifest integrity validation failed")
    if (
        manifest.get("dataset_name") != DATASET_NAME
        or manifest.get("dataset_source") != DATASET_SOURCE
        or str(manifest.get("dataset_version")) != DATASET_VERSION
    ):
        raise ValueError("Dataset identity does not match the approved Chapter 26 source")
    configuration = manifest.get("split_configuration")
    if not isinstance(configuration, dict) or any(
        configuration.get(key) != value for key, value in EXPECTED_SPLIT_CONFIG.items()
    ):
        raise ValueError("Split manifest does not match the frozen 70/15/15 seed-42 protocol")
    if manifest.get("row_counts", {}).get("train") != EXPECTED_TRAIN_ROWS:
        raise ValueError("Split manifest has an unexpected train size")
    if manifest.get("row_counts") != {"train": 2800, "validation": 600, "test": 600}:
        raise ValueError("Split manifest partition sizes do not match the approved dataset")
    return manifest


def _require_no_partition_overlap(train_frame: Any, validation_frame: Any) -> None:
    if set(train_frame["ticket_id"]) & set(validation_frame["ticket_id"]):
        raise ValueError("Train and validation partitions overlap by ticket ID")
    if set(train_frame["ticket_text"]) & set(validation_frame["ticket_text"]):
        raise ValueError("Train and validation partitions overlap by exact text")


def run_chapter33(
    *,
    split_dir: Path,
    chapter28_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    from ai_engine.classification.calibration import (
        CALIBRATED_SKOPS_TRUSTED_TYPES,
        CALIBRATION_FOLDS,
        CALIBRATION_METHOD,
        CALIBRATION_SEED,
        DATASET_PROVENANCE,
        build_chapter33_estimator,
        load_verified_chapter33_partition,
    )
    from ai_engine.classification.data import load_generated_classification_splits
    from mlops.mlflow.tracking import (
        log_json_artifact,
        log_metrics,
        log_sklearn_model,
        start_experiment_run,
    )

    split_dir = split_dir.expanduser().resolve()
    chapter28_dir = chapter28_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if REPOSITORY_ROOT == output_dir or REPOSITORY_ROOT in output_dir.parents:
        raise ValueError("Chapter 33 outputs must remain outside the Git checkout")
    if output_dir.exists():
        raise FileExistsError("Chapter 33 output exists; refusing to overwrite any prior run")
    if not split_dir.is_dir() or not chapter28_dir.is_dir():
        raise FileNotFoundError("Approved split or Chapter 28 configuration directory is missing")

    manifest = _check_pretest_split_contract(split_dir)
    selected_configuration, selected_name = _load_frozen_chapter28_config(chapter28_dir)
    train = load_verified_chapter33_partition(split_dir, "train")
    started = perf_counter()
    model = build_chapter33_estimator()
    model.fit(list(train.data.texts), list(train.data.labels))
    training_duration = perf_counter() - started
    if tuple(str(label) for label in model.classes_) != LABELS:
        raise ValueError("Calibrated class order does not match the frozen four-label contract")

    # Validation is read only after model fitting and is used for descriptive diagnostics.
    validation = load_verified_chapter33_partition(split_dir, "validation")
    _require_no_partition_overlap(train.frame, validation.frame)
    validation_probabilities = np.asarray(model.predict_proba(list(validation.data.texts)))
    validation_metrics = _metrics(validation.data.labels, validation_probabilities)

    output_dir.mkdir(parents=True, exist_ok=False)
    artifact_path = output_dir / "selected_pipeline.skops"
    sio.dump(model, artifact_path)
    untrusted_types = sorted(sio.get_untrusted_types(file=artifact_path))
    if untrusted_types != sorted(CALIBRATED_SKOPS_TRUSTED_TYPES):
        raise ValueError("skops artifact declares an unapproved custom type")
    reloaded = sio.load(artifact_path, trusted=list(CALIBRATED_SKOPS_TRUSTED_TYPES))
    reloaded_probabilities = np.asarray(reloaded.predict_proba(list(validation.data.texts)))
    if not np.allclose(validation_probabilities, reloaded_probabilities, rtol=0.0, atol=1e-12):
        raise ValueError("skops reload changed validation probability outputs")

    code_provenance = _safe_code_provenance()
    if not code_provenance["fingerprint_complete"]:
        raise RuntimeError("Complete scoped code fingerprint could not be established")
    train_path = split_dir / "train.csv"
    freeze_record = {
        "chapter": 33,
        "state": "frozen_before_test_access",
        "dataset_provenance": DATASET_PROVENANCE,
        "dataset_name": manifest["dataset_name"],
        "dataset_source": manifest["dataset_source"],
        "dataset_version": str(manifest["dataset_version"]),
        "training_data_fingerprint": manifest["training_data_fingerprint"],
        "train_csv_sha256": _sha256(train_path),
        "split_manifest_sha256": _sha256(split_dir / "manifest.json"),
        "selected_chapter28_candidate": selected_name,
        "selected_configuration": selected_configuration,
        "calibration": {
            "method": CALIBRATION_METHOD,
            "strategy": CALIBRATION_STRATEGY,
            "folds": CALIBRATION_FOLDS,
            "random_seed": CALIBRATION_SEED,
            "ensemble": False,
            "preprocessing_inside_each_fold": True,
            "fit_partition": "train_only",
        },
        "label_order": list(LABELS),
        "anonymizer_version": "1.0.0",
        "training_duration_seconds": training_duration,
        "validation_metrics_descriptive_only": validation_metrics,
        "artifact": {
            "filename": artifact_path.name,
            "format": "skops",
            "sha256": _sha256(artifact_path),
            "untrusted_types": untrusted_types,
            "explicitly_trusted_types": list(CALIBRATED_SKOPS_TRUSTED_TYPES),
        },
        "runtime_versions": {
            package: version(package)
            for package in ("python", "scikit-learn", "numpy", "pandas", "skops", "mlflow")
            if package != "python"
        },
        "python_version": sys.version.split()[0],
        "code_provenance": code_provenance,
        "license_status": "UNKNOWN / UNVERIFIED",
        "redistribution_status": "NOT APPROVED",
        "test_accessed": False,
    }
    _json_write(output_dir / "pretest_freeze.json", freeze_record)

    # This is the first operation that reads the test CSV. The complete strict
    # loader also revalidates all manifest hashes and split-overlap invariants.
    all_splits = load_generated_classification_splits(split_dir)
    test_probabilities = np.asarray(model.predict_proba(list(all_splits.test.texts)))
    test_metrics = _metrics(all_splits.test.labels, test_probabilities)
    test_record = {
        "split": "test",
        "evaluation_count": 1,
        "selection_or_calibration_used": False,
        "metrics": test_metrics,
    }
    _json_write(output_dir / "final_test_metrics.json", test_record)

    # Keep MLflow local and isolated; this script never configures aliases or remote URIs.
    store = output_dir / "mlflow_store"
    store.mkdir()
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(store / 'mlflow.db').as_posix()}"
    os.environ["ACSS_MLFLOW_LOCAL_STORE"] = str(store)
    os.environ["MLFLOW_EXPERIMENT_AUTO_TRIAGE"] = "acss-chapter33-calibrated-classification"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    from mlops.mlflow.tracking import configure_tracking

    tracking_uri = configure_tracking()
    if not tracking_uri.startswith("sqlite:///") or Path(tracking_uri.removeprefix("sqlite:///" )).resolve() != (store / "mlflow.db").resolve():
        raise RuntimeError("Chapter 33 tracking did not resolve to its isolated local SQLite store")

    calibration_reference = (
        f"train-only:{manifest['training_data_fingerprint']}:{CALIBRATION_STRATEGY}"
    )
    tags = {
        "acss.component": "classification",
        "acss.task": "multilingual_type",
        "acss.run.kind": "training",
        "acss.dataset.provenance": DATASET_PROVENANCE,
        "acss.dataset.version": "kaggle-v8-derived-splits-v1",
        "acss.model.family": "LinearSVC",
        "acss.anonymizer.version": "1.0.0",
        "acss.preprocessing.contract": PREPROCESSING_CONTRACT,
        "acss.label.contract": json.dumps(list(LABELS), separators=(",", ":")),
        "acss.confidence.method": "predict_proba:max_class_probability",
        "acss.confidence.calibrated": "true",
        "acss.confidence.calibration_reference": calibration_reference,
        "acss.confidence.calibration.method": CALIBRATION_METHOD,
        "acss.confidence.calibration.strategy": CALIBRATION_STRATEGY,
        "acss.confidence.calibration.empirical_status": "quality_not_certified_validation_diagnostic_only",
        "acss.code.version": code_provenance["code_version"],
        "acss.code.state": code_provenance["code_state"],
        "acss.code.fingerprint": str(code_provenance["working_tree_fingerprint"]),
        "acss.split.manifest.sha256": _sha256(split_dir / "manifest.json"),
    }
    parameters = {
        "selected_chapter28_candidate": selected_name,
        "estimator": "LinearSVC",
        "estimator_configuration": selected_configuration,
        "calibration_method": CALIBRATION_METHOD,
        "calibration_folds": CALIBRATION_FOLDS,
        "calibration_seed": CALIBRATION_SEED,
        "calibration_ensemble": False,
        "calibration_fit_partition": "train_only",
        "preprocessing_inside_cv": True,
        "train_size": len(train.data.texts),
        "validation_size": len(validation.data.texts),
        "test_size": len(all_splits.test.texts),
        "training_duration_seconds": training_duration,
        "training_data_fingerprint": manifest["training_data_fingerprint"],
        "train_csv_sha256": freeze_record["train_csv_sha256"],
        "artifact_sha256": freeze_record["artifact"]["sha256"],
    }
    run_id = ""
    with start_experiment_run(
        "auto_triage", run_name="chapter33-linearsvc-sigmoid-oof-calibrated",
        parameters=parameters, tags=tags,
    ) as run:
        run_id = run.info.run_id
        log_metrics({
            f"validation_{key}": validation_metrics[key]
            for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted")
        })
        log_metrics({
            f"test_{key}": test_metrics[key]
            for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted")
        })
        log_json_artifact(freeze_record, "protocol/pretest_freeze.json")
        log_json_artifact(test_record, "evaluation/final_test_metrics.json")
        log_sklearn_model(
            model,
            serialization_format="skops",
            skops_trusted_types=list(CALIBRATED_SKOPS_TRUSTED_TYPES),
        )

    # Register only in the isolated local SQLite store to exercise the Chapter
    # 31.2 resolver. No alias is created, and no remote Registry is contacted.
    import mlflow
    from mlflow import MlflowClient
    from mlops.mlflow.serving import resolve_classification_model

    client = MlflowClient()
    mlflow.register_model(f"runs:/{run_id}/model", REGISTRY_MODEL_NAME, await_registration_for=60)
    registered_versions = client.search_model_versions(f"name='{REGISTRY_MODEL_NAME}'")
    if len(registered_versions) != 1:
        raise RuntimeError("Isolated Chapter 33 Registry did not contain exactly one version")
    registered = registered_versions[0]
    for key, value in tags.items():
        client.set_model_version_tag(REGISTRY_MODEL_NAME, registered.version, key, value)
    resolved = resolve_classification_model(
        REGISTRY_MODEL_NAME, version=registered.version, allow_synthetic=False
    )
    probe = [
        "network outage incident troubleshooting",
        "request account access permissions",
        "recurring database problem investigation",
        "planned software change deployment",
    ]
    before = np.asarray(model.predict_proba(probe))
    after = np.asarray(resolved.model.predict_proba(probe))
    if not np.allclose(before, after, rtol=0.0, atol=1e-12):
        raise RuntimeError("Chapter 31.2 resolver changed calibrated model predictions")
    _json_write(output_dir / "execution_record.json", {
        "run_id": run_id,
        "tracking_uri": tracking_uri,
        "registered_model_name": REGISTRY_MODEL_NAME,
        "registered_version": str(registered.version),
        "aliases": [],
        "registry_scope": "isolated local SQLite only",
        "serving_resolver_compatibility": "passed",
        "synthetic_prediction_reload_equivalence": "passed",
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "test_evaluation_count": 1,
        "artifact_sha256": freeze_record["artifact"]["sha256"],
        "code_provenance": code_provenance,
        "license_status": "UNKNOWN / UNVERIFIED",
        "redistribution_status": "NOT APPROVED",
    })
    return {
        "output_dir": str(output_dir),
        "run_id": run_id,
        "registered_version": str(registered.version),
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "artifact_sha256": freeze_record["artifact"]["sha256"],
        "code_provenance": code_provenance,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--chapter28-dir", type=Path, default=DEFAULT_CHAPTER28_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run_chapter33(
        split_dir=args.split_dir,
        chapter28_dir=args.chapter28_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
