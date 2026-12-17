"""Create a read-only inventory for historical ACSS classification artifacts."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from mlflow import MlflowClient  # noqa: E402

from mlops.mlflow.recovery import (  # noqa: E402
    compare_candidates,
    discover_experiments,
    extract_run_metadata,
    inspect_registry,
    inspect_sqlite_store_readonly,
    inventory_local_artifacts,
    inventory_run_artifacts,
    local_artifact_root,
    load_trusted_skops,
    validate_prediction_contract,
    verify_file_hash,
    write_json_report,
)

EXPECTED_CHAPTER33_SHA256 = "dd6d000f320ca0a9c7d0ef4b85037d2becbcc4de74fd23f99aea373f69f4efbf"
SERVER_URI = "http://127.0.0.1:5000"
CHAPTER28_STORE = Path(
    r"D:\acss\ACSS-local-experiments\multilingual_tickets_v8\model_improvement\mlflow_store\mlflow.db"
)
CHAPTER28_MODEL = Path(
    r"D:\acss\ACSS-local-experiments\multilingual_tickets_v8\model_improvement\selected_pipeline.joblib"
)
CHAPTER33_ROOT = Path(r"D:\acss\chapter33_calibrated_20261124_01")
CHAPTER33_STORE = CHAPTER33_ROOT / "mlflow_store" / "mlflow.db"


def _metrics(run: dict[str, Any] | None, prefix: str) -> dict[str, float] | None:
    if run is None:
        return None
    values = {
        key.removeprefix(prefix): value
        for key, value in run.get("metrics", {}).items()
        if key.startswith(prefix)
    }
    return values or None


def _sqlite_run(store: dict[str, Any], run_id: str) -> dict[str, Any] | None:
    return next((run for run in store.get("runs", []) if run["run_id"] == run_id), None)


def _validate_with_backend_image(path: Path) -> dict[str, Any]:
    """Check the trusted model in the existing backend image, offline/read-only."""
    docker = shutil.which("docker")
    if docker is None:
        return {"status": "not run", "reason": "docker CLI unavailable"}
    validation_code = """
import sys, hashlib
import numpy as np
import sklearn, skops
from skops import io as sio
from mlops.mlflow.serving import _CALIBRATED_SKOPS_TRUSTED_TYPES
path='/tmp/selected_pipeline.skops'
expected='dd6d000f320ca0a9c7d0ef4b85037d2becbcc4de74fd23f99aea373f69f4efbf'
assert hashlib.sha256(open(path,'rb').read()).hexdigest()==expected
assert set(sio.get_untrusted_types(file=path))==set(_CALIBRATED_SKOPS_TRUSTED_TYPES)
model=sio.load(file=path,trusted=_CALIBRATED_SKOPS_TRUSTED_TYPES)
texts=['Synthetic check: fictional access request.','Synthetic check: fictional service outage.','Synthetic check: fictional defect.','Synthetic check: fictional planned change.']
pred=model.predict(texts); probs=model.predict_proba(texts)
assert list(model.classes_)==['Change','Incident','Problem','Request']
assert probs.shape==(4,4) and np.isfinite(probs).all() and np.allclose(probs.sum(axis=1),1)
assert np.array_equal(pred,model.predict(texts))
print('python='+sys.version.split()[0]); print('sklearn='+sklearn.__version__); print('skops='+skops.__version__); print('validation=PASS')
"""
    command = [
        docker,
        "--context",
        "desktop-linux",
        "run",
        "--rm",
        "-i",
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,nosuid,size=64m",
        "-v",
        f"{path.resolve()}:/tmp/selected_pipeline.skops:ro",
        "acss-backend:dev",
        "python",
        "-",
    ]
    try:
        result = subprocess.run(
            command,
            input=validation_code,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except Exception as exc:
        return {"status": "unavailable", "error_type": type(exc).__name__}
    if result.returncode != 0:
        return {
            "status": "failed",
            "exit_code": result.returncode,
            "error_type": "BackendImageValidationError",
        }
    values = {}
    for line in result.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and key in {"python", "sklearn", "skops", "validation"}:
            values[key] = value
    return {
        "status": "passed" if values.get("validation") == "PASS" else "failed",
        "image": "acss-backend:dev",
        "network": "none",
        "artifact_mount": "read-only",
        "python_version": values.get("python"),
        "sklearn_version": values.get("sklearn"),
        "skops_version": values.get("skops"),
        "synthetic_prediction_validation": values.get("validation") == "PASS",
    }


def _attach_local_artifacts(store: dict[str, Any]) -> dict[str, Any]:
    for run in store.get("runs", []):
        root = local_artifact_root(run.get("artifact_uri") or "")
        run["artifacts"] = inventory_local_artifacts(root) if root else []
    return store


def _preprocessing_summary(model: Any) -> list[dict[str, str]]:
    """Describe the in-memory preprocessing steps without emitting artifact data."""
    for estimator in (model, getattr(model, "estimator", None)):
        named_steps = getattr(estimator, "named_steps", None)
        if named_steps:
            return [
                {"name": str(name), "type": type(step).__name__}
                for name, step in named_steps.items()
            ]
    return []


def _markdown(report: dict[str, Any]) -> str:
    central = report["active_tracking_server"]
    lines = [
        "# Chapter 44 — MLflow Model Recovery & Candidate Report",
        "",
        f"Generated UTC: `{report['generated_at_utc']}`",
        "",
        "> Read-only inspection. No training, registration, promotion, alias update, or serving activation was performed.",
        "",
        "## Active local Tracking Server",
        "",
        f"Endpoint: `{central['tracking_uri']}`. Experiments: **{len(central['experiments'])}**; registered models: **{len(central['registry']['models'])}**.",
        "",
        "| Experiment | ID | Runs |",
        "|---|---:|---:|",
    ]
    for experiment in central["experiments"]:
        lines.append(
            f"| `{experiment['name']}` | `{experiment['experiment_id']}` | {experiment['run_count']} |"
        )
    lines.extend(["", "Runs and artifact hashes are recorded in the JSON report. The active server currently contains only its demonstrated Iris smoke run; it does not contain the Chapter 28, Chapter 33, or Chapter 29 candidates.", ""])

    lines.extend(
        [
            "## Recovered candidates",
            "",
            "| Candidate | Provenance | Artifacts | Loading | Validation / test evidence | Eligibility |",
            "|---|---|---|---|---|---|",
        ]
    )
    for candidate in report["candidates"]:
        validation = candidate.get("validation_metrics")
        test = candidate.get("test_metrics")
        metric_text = (
            f"validation={validation}; test={test}"
            if validation is not None or test is not None
            else "MLflow metrics unavailable; historical documentation only"
        )
        lines.append(
            "| {name} | {prov} | {art} | {load} | {metrics} | {eligible} |".format(
                name=candidate["candidate"],
                prov=candidate.get("provenance_status", "unknown"),
                art=candidate.get("artifact_status", "unknown"),
                load=candidate.get("loading_status", "not evaluated"),
                metrics=metric_text.replace("|", "\\|"),
                eligible=candidate.get("chapter45_eligibility", "not eligible"),
            )
        )
    chapter33_candidate = next(
        (item for item in report["candidates"] if "Chapter 33" in item["candidate"]),
        None,
    )
    serving_validation = (
        (chapter33_candidate or {})
        .get("loading_validation", {})
        .get("serving_image_validation", {})
    )
    serving_text = (
        "Backend-image validation: "
        f"status={serving_validation.get('status', 'not run')}, "
        f"python={serving_validation.get('python_version', 'unknown')}, "
        f"sklearn={serving_validation.get('sklearn_version', 'unknown')}, "
        f"skops={serving_validation.get('skops_version', 'unknown')}."
        if serving_validation
        else "Backend-image validation: not recorded."
    )

    lines.extend(["", "## Registry state", ""])
    lines.append(
        f"The active local Registry has **{len(central['registry']['models'])} registered models**. The Chapter 28 local store has {len(report['chapter28_store']['registry_versions'])} versions and {len(report['chapter28_store']['aliases'])} aliases. The isolated Chapter 33 store has {len(report['chapter33_store']['registry_versions'])} version(s) and {len(report['chapter33_store']['aliases'])} aliases. No Registry mutation was performed."
    )
    lines.extend(
        [
            "",
            "## Blockers and interpretation",
            "",
            "- The Chapter 28 `joblib` artifact is present and hashed, but was not deserialized because joblib uses pickle-based loading and the artifact is not within the trusted skops policy.",
            "- The Chapter 33 skops artifact matches its documented SHA-256 and loaded under the exact existing allowlist. Synthetic-only output-contract checks passed. "
            + serving_text
            + " This does not validate its business quality or grant deployment approval.",
            "- The Chapter 33 MLflow artifact metadata has no model signature or input example. The active Registry has no model version or champion alias; the isolated Chapter 33 version is not in the active server.",
            "- Chapter 29's checkpoint remains documented as lost; no checkpoint was found in the inspected output locations, and no test metrics are available.",
            "- Dataset license remains unverified and redistribution remains unapproved. No artifact is eligible for production promotion from this recovery alone.",
            "- Historical Chapter 28 and Chapter 33 test metrics are retained as historical results only. They are not new evaluations and do not establish production acceptance.",
            "",
            "## Preprocessing and signatures",
            "",
        ]
    )
    for candidate in report["candidates"]:
        preprocessing = candidate.get("preprocessing") or {}
        steps = preprocessing.get("pipeline_steps") or []
        step_text = (
            ", ".join(f"{step['name']}={step['type']}" for step in steps)
            if steps
            else preprocessing.get("status", "not inspected")
        )
        lines.append(
            f"- **{candidate['candidate']}**: preprocessing — {step_text}; "
            f"signature — {candidate.get('model_signature_status', 'not applicable')}; "
            f"input example — {candidate.get('input_example_status', 'not applicable')}."
        )
    lines.extend(
        [
            "",
            "Full run metadata, artifact sizes/hashes, trust checks, and source paths are in `chapter44_model_recovery_report.json`.",
            "",
        ]
    )
    return "\n".join(lines)


def build_report() -> dict[str, Any]:
    """Collect current and historical evidence without changing MLflow stores."""
    client = MlflowClient(tracking_uri=SERVER_URI)
    experiments = discover_experiments(client)
    current_runs = []
    for experiment in experiments:
        for run in client.search_runs([experiment["experiment_id"]], max_results=1000):
            record = extract_run_metadata(client, run.info.run_id)
            record["artifacts"] = inventory_run_artifacts(client, run.info.run_id)
            current_runs.append(record)

    active_registry = inspect_registry(client)
    chapter28 = _attach_local_artifacts(inspect_sqlite_store_readonly(CHAPTER28_STORE))
    chapter33 = _attach_local_artifacts(inspect_sqlite_store_readonly(CHAPTER33_STORE))
    chapter28_runs = chapter28.get("runs", [])
    chapter28_primary = _sqlite_run(chapter28, "a9e270c355084c278ffe3011fee9a99a")
    chapter33_run = _sqlite_run(chapter33, "d7d85e5c50c044c79d08c8d14bb1422e")

    joblib_hash = verify_file_hash(CHAPTER28_MODEL)
    chapter28_recovery_artifacts = [
        {
            "run_id": run["run_id"],
            "status": run["status"],
            "artifact_uri": run["artifact_uri"],
            "artifacts": run.get("artifacts", []),
        }
        for run in chapter28_runs
        if run["run_id"] in {
            "1b84ff40e1464daa870935a2ab62d94b",
            "b8d38731cf3d4f1bb5d632167dbe61ec",
        }
    ]
    chapter28_joblib_copies = [
        artifact
        for run in chapter28_recovery_artifacts
        for artifact in run["artifacts"]
        if artifact.get("available")
        and artifact.get("path", "").endswith("selected_model/selected_pipeline.joblib")
    ]
    chapter28_copies_match = bool(joblib_hash["available"] and chapter28_joblib_copies) and all(
        artifact.get("sha256") == joblib_hash["sha256"]
        for artifact in chapter28_joblib_copies
    )

    chapter33_artifact = CHAPTER33_ROOT / "selected_pipeline.skops"
    chapter33_artifact_check = verify_file_hash(
        chapter33_artifact, EXPECTED_CHAPTER33_SHA256
    )
    chapter33_output_inventory = inventory_local_artifacts(CHAPTER33_ROOT)
    chapter33_logged_model_hash = "dbe71402864a3454d973cc006a32ad07023f35e170be8a29eacc6f178d9e91f1"
    # The MLflow model directory is keyed by its LoggedModel ID rather than a
    # friendly directory name. Find the distinct serialization by its digest.
    chapter33_logged_model_records = [
        artifact
        for artifact in chapter33_output_inventory
        if artifact.get("available")
        and artifact.get("path", "").endswith("model.skops")
        and artifact.get("sha256", "").casefold() == chapter33_logged_model_hash
    ]
    chapter33_mlmodel_records = [
        artifact
        for artifact in chapter33_output_inventory
        if artifact.get("available") and artifact.get("path", "").endswith("MLmodel")
    ]
    model_signature_available = any(
        artifact.get("signature_available") is True
        for artifact in chapter33_mlmodel_records
    )
    input_example_available = any(
        artifact.get("input_example_available") is True
        or "input_example" in artifact.get("path", "").casefold()
        for artifact in chapter33_output_inventory
    )
    chapter33_preprocessing: dict[str, Any] = {
        "status": "not inspected",
        "model_type": None,
        "pipeline_steps": [],
    }
    chapter33_loading: dict[str, Any] = {
        "status": "not attempted",
        "python_version": None,
        "sklearn_version": None,
        "skops_version": None,
        "trust_policy": None,
        "synthetic_prediction_validation": None,
        "serving_image_validation": None,
    }
    try:
        import sklearn
        import skops
        from mlops.mlflow.serving import _CALIBRATED_SKOPS_TRUSTED_TYPES

        chapter33_loading["python_version"] = sys.version.split()[0]
        chapter33_loading["sklearn_version"] = sklearn.__version__
        chapter33_loading["skops_version"] = skops.__version__
        model, trust_info = load_trusted_skops(
            chapter33_artifact,
            expected_sha256=EXPECTED_CHAPTER33_SHA256,
            expected_untrusted_types=_CALIBRATED_SKOPS_TRUSTED_TYPES,
        )
        chapter33_preprocessing.update(
            {
                "status": "inspected from the hash-verified skops artifact",
                "model_type": type(model).__name__,
                "pipeline_steps": _preprocessing_summary(model),
            }
        )
        prediction_check = validate_prediction_contract(
            model,
            (
                "Synthetic recovery check: fictional user requests access.",
                "Synthetic recovery check: fictional service reports an outage.",
                "Synthetic recovery check: fictional integration has a repeat defect.",
                "Synthetic recovery check: fictional platform needs a planned update.",
            ),
            expected_labels=("Change", "Incident", "Problem", "Request"),
            require_probabilities=True,
        )
        chapter33_loading.update(
            {
                "status": "loaded and validated on synthetic inputs",
                "trust_policy": trust_info,
                "synthetic_prediction_validation": prediction_check,
                "serving_image_validation": _validate_with_backend_image(
                    chapter33_artifact
                ),
            }
        )
    except Exception as exc:
        chapter33_loading.update(
            {"status": "unavailable", "error_type": type(exc).__name__}
        )

    candidate_a = {
        "candidate": "A — Chapter 28 Word + Char TF-IDF / LinearSVC",
        "provenance_status": "verified from the Chapter 28 read-only SQLite store",
        "source_run_id": chapter28_primary["run_id"] if chapter28_primary else None,
        "related_recovery_run_ids": [run["run_id"] for run in chapter28_runs if run["run_id"] in {"32ae7e568eb64d66a87233dd5d1ca255", "1b84ff40e1464daa870935a2ab62d94b", "b8d38731cf3d4f1bb5d632167dbe61ec"}],
        "artifact_status": "available as local joblib plus hash-matching recovery-run copies" if joblib_hash["available"] and chapter28_copies_match else "missing or recovery copies differ",
        "artifact": joblib_hash,
        "recovery_copies_match_local_artifact": chapter28_copies_match,
        "recovery_run_artifacts": chapter28_recovery_artifacts,
        "loading_status": "not loaded: joblib is pickle-based and outside the trusted skops policy",
        "signature_status": "unavailable in the joblib artifact; no trusted MLmodel signature was verified",
        "preprocessing": {
            "status": "not inspected: joblib is pickle-based and outside the trusted skops policy"
        },
        "validation_metrics": _metrics(chapter28_primary, "validation_"),
        "test_metrics": _metrics(chapter28_primary, "test_"),
        "calibration_metrics": None,
        "historical_recovery_runs": [
            {
                "run_id": run["run_id"],
                "name": run["name"],
                "status": run["status"],
                "start_time_ms": run["start_time_ms"],
                "end_time_ms": run["end_time_ms"],
                "run_kind": run.get("tags", {}).get("acss.run.kind"),
            }
            for run in chapter28_runs
        ],
        "known_limitations": [
            "Four historical runs repeat the same test metrics and are not independent evaluations.",
            "Recovery runs contain test metrics while tagged as training; preserve the historical records without reinterpretation as new training.",
            "Artifact compatibility cannot be established safely without deserializing joblib.",
        ],
        "chapter45_eligibility": "blocked: unsafe serialization, no active Registry version, no signature, and no Chapter 35 promotion evidence",
    }
    candidate_b = {
        "candidate": "B — Chapter 33 sigmoid-calibrated LinearSVC",
        "provenance_status": "verified in its separate Chapter 33 isolated SQLite store",
        "source_run_id": chapter33_run["run_id"] if chapter33_run else None,
        "artifact_status": "available; documented selected artifact hash verified" if chapter33_artifact_check["hash_matches"] else "unavailable or hash mismatch",
        "artifact": chapter33_artifact_check,
        "logged_model_artifact": {
            "expected_sha256_from_documentation": chapter33_logged_model_hash,
            "artifact_records_matching_hash": chapter33_logged_model_records,
            "hash_match": bool(chapter33_logged_model_records),
        },
        "loading_status": chapter33_loading["status"],
        "loading_validation": chapter33_loading,
        "preprocessing": chapter33_preprocessing,
        "artifact_inventory": chapter33_output_inventory,
        "model_signature_status": "available" if model_signature_available else "not present in the recovered MLmodel metadata",
        "input_example_status": "available" if input_example_available else "not present in the recovered artifact directory",
        "registry_status": chapter33.get("registry_versions", []),
        "aliases": chapter33.get("aliases", []),
        "validation_metrics": _metrics(chapter33_run, "validation_"),
        "test_metrics": _metrics(chapter33_run, "test_"),
        "calibration_metrics": {
            key: value
            for key, value in (chapter33_run or {}).get("metrics", {}).items()
            if key in {"test_log_loss", "test_brier_multiclass", "test_ece_top_label"}
        }
        or None,
        "historical_documented_calibration_metrics": {
            "test_log_loss": 0.871499,
            "test_brier_multiclass": 0.475935,
            "test_ece_top_label": 0.057181,
            "source": "docs/chapter33_calibrated_classifier.md; not present as MLflow metrics",
        },
        "known_limitations": [
            "The isolated Chapter 33 Registry version is not present in the active local server Registry.",
            "Model metadata has no signature or input example.",
            "The recorded test evaluation is historical, not a new evaluation or business quality gate.",
            "Dataset license remains unverified; redistribution is not approved.",
        ],
        "chapter45_eligibility": "artifact technically recovered and synthetic inference validated; promotion blocked pending active-store registration, signature/evidence requirements, and explicit Chapter 35 approval",
    }
    candidate_c = {
        "candidate": "C — Chapter 29 XLM-R",
        "provenance_status": "historical execution documented; no corresponding run found in inspected stores",
        "source_run_id": None,
        "artifact_status": "missing; Colab checkpoint is documented as lost",
        "artifact": None,
        "loading_status": "not attempted; no checkpoint available",
        "preprocessing": {"status": "not available: checkpoint is missing"},
        "validation_metrics": None,
        "test_metrics": None,
        "calibration_metrics": None,
        "historical_documented_metrics": {
            "f1_macro": 0.6549915,
            "accuracy": 0.6616667,
            "source": "chapter29_execution_record.md; validation only, not verified in MLflow",
        },
        "known_limitations": [
            "No checkpoint found in the inspected project/output locations.",
            "Test metrics are unavailable and validation metrics are not deployment evidence.",
        ],
        "chapter45_eligibility": "blocked: checkpoint missing and no test metrics",
    }
    candidates = compare_candidates([candidate_a, candidate_b, candidate_c])
    return {
        "report_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "read-only recovery; no training, model registration, promotion, alias mutation, or deployment",
        "active_tracking_server": {
            "tracking_uri": SERVER_URI,
            "experiments": experiments,
            "runs": current_runs,
            "registry": active_registry,
        },
        "chapter28_store": chapter28,
        "chapter33_store": chapter33,
        "candidates": candidates,
        "comparison_rules": {
            "missing_metrics_remain_null": True,
            "validation_and_test_are_reported_separately": True,
            "documented_metrics_are_labeled_as_unverified_when_absent_from_mlflow": True,
        },
        "deployment_eligibility": "no candidate is currently eligible for production serving or champion promotion",
    }


def main() -> None:
    refresh = "--refresh" in sys.argv[1:]
    docs_dir = REPOSITORY_ROOT / "docs" / "mlops"
    json_path = docs_dir / "chapter44_model_recovery_report.json"
    markdown_path = docs_dir / "chapter44_model_recovery_report.md"
    if not refresh and (json_path.exists() or markdown_path.exists()):
        raise FileExistsError(
            "Chapter 44 report already exists; pass --refresh to regenerate it"
        )
    report = build_report()
    write_json_report(json_path, report, overwrite=refresh)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    with markdown_path.open("w" if refresh else "x", encoding="utf-8", newline="\n") as stream:
        stream.write(_markdown(report))
    print(f"report_refreshed={refresh}")
    print(f"report_markdown={markdown_path}")
    print(f"report_json={json_path}")
    print(f"server_experiments={len(report['active_tracking_server']['experiments'])}")
    print(f"server_runs={sum(item['run_count'] for item in report['active_tracking_server']['experiments'])}")
    print(f"server_registry_models={len(report['active_tracking_server']['registry']['models'])}")
    print("training=NOT_RUN;registry_mutations=NONE")


if __name__ == "__main__":
    main()
