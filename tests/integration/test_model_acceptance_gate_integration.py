"""Integration tests for evidence loading and report generation.

The primary fixture is a synthetic recovery report written to ``tmp_path``.
An optional guarded test loads the real Chapter 44 report when it is present;
that test is read-only and makes no evaluation or promotion claim.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from mlops.evaluation.model_acceptance import BusinessAcceptanceCriteria
from mlops.evaluation.model_acceptance_gate import (
    AcceptanceStatus,
    GatePolicy,
    generate_acceptance_report,
    load_candidates_from_recovery_report,
    verify_artifact_hash,
)

_REAL_REPORT = Path(__file__).resolve().parents[2] / "docs/mlops/chapter44_model_recovery_report.json"


def _run(run_id: str, tags: dict[str, str], params: dict[str, str]) -> dict[str, object]:
    return {"run_id": run_id, "status": "FINISHED", "tags": tags, "params": params}


def _recovery_payload() -> dict[str, object]:
    shared_tags = {
        "acss.dataset.version": "synthetic-v1",
        "acss.split.manifest.sha256": "a" * 64,
        "acss.task": "synthetic_task",
        "acss.model.family": "SyntheticLinearSVC",
    }
    run_a = _run(
        "run-a",
        shared_tags,
        {"dataset_provenance": "synthetic-fixture-provenance"},
    )
    run_b = _run(
        "run-b",
        {
            **shared_tags,
            "acss.preprocessing.contract": "pii>features>linearsvc>calibrated_cv_sigmoid:v1",
            "acss.code.fingerprint": "sha256:" + "b" * 64,
        },
        {"dataset_provenance": "synthetic-fixture-provenance"},
    )
    metrics = {
        "accuracy": 0.66,
        "precision_macro": 0.66,
        "recall_macro": 0.63,
        "f1_macro": 0.64,
        "f1_weighted": 0.65,
    }
    return {
        "report_version": 1,
        "active_tracking_server": {"runs": [], "registry": {"models": []}},
        "chapter28_store": {"runs": [run_a]},
        "chapter33_store": {"runs": [run_b]},
        "candidates": [
            {
                "candidate": "A — synthetic TF-IDF / LinearSVC",
                "source_run_id": "run-a",
                "provenance_status": "synthetic-fixture",
                "artifact": {
                    "path": "D:/synthetic/model.joblib",
                    "available": True,
                    "sha256": "c" * 64,
                    "expected_sha256": None,
                },
                "artifact_inventory": [{"signature_available": None}],
                "loading_validation": {},
                "preprocessing": {"status": "not inspected"},
                "validation_metrics": dict(metrics),
                "test_metrics": dict(metrics),
                "known_limitations": ["synthetic fixture"],
            },
            {
                "candidate": "B — synthetic calibrated LinearSVC",
                "source_run_id": "run-b",
                "provenance_status": "synthetic-fixture",
                "artifact": {
                    "path": "D:/synthetic/model.skops",
                    "available": True,
                    "sha256": "d" * 64,
                    "expected_sha256": "d" * 64,
                },
                "artifact_inventory": [{"signature_available": False}],
                "loading_validation": {
                    "python_version": "3.11.8",
                    "sklearn_version": "1.7.2",
                    "skops_version": "0.16.0",
                    "synthetic_prediction_validation": {
                        "predictions_deterministic": True,
                        "probabilities_available": True,
                    },
                },
                "preprocessing": {
                    "status": "inspected from hash-verified artifact",
                    "model_type": "CalibratedClassifierCV",
                    "pipeline_steps": [{"name": "pii"}, {"name": "features"}],
                },
                "historical_documented_calibration_metrics": {
                    "test_log_loss": 0.87,
                    "source": "synthetic-fixture",
                },
                "validation_metrics": dict(metrics),
                "test_metrics": dict(metrics),
                "known_limitations": ["synthetic fixture"],
            },
            {
                "candidate": "C — synthetic lost checkpoint",
                "source_run_id": None,
                "provenance_status": "synthetic-fixture",
                "artifact": None,
                "artifact_inventory": [],
                "loading_validation": {},
                "preprocessing": {"status": "not available"},
                "validation_metrics": None,
                "test_metrics": None,
                "known_limitations": ["checkpoint missing"],
            },
        ],
    }


def _write_report(tmp_path: Path) -> Path:
    path = tmp_path / "recovery_report.json"
    path.write_text(json.dumps(_recovery_payload()), encoding="utf-8")
    return path


def test_loader_preserves_recorded_evidence_and_missing_fields(tmp_path: Path) -> None:
    candidates = load_candidates_from_recovery_report(_write_report(tmp_path))

    assert [candidate.candidate_id for candidate in candidates] == [
        "A — synthetic TF-IDF / LinearSVC",
        "B — synthetic calibrated LinearSVC",
        "C — synthetic lost checkpoint",
    ]
    assert candidates[0].artifact.serialization_format == "joblib"
    assert candidates[0].artifact.signature_present is False
    assert candidates[1].preprocessing.contract == (
        "pii>features>linearsvc>calibrated_cv_sigmoid:v1"
    )
    assert candidates[1].dependencies.versions["scikit-learn"] == "1.7.2"
    assert candidates[1].evaluation_detail.probabilities_available is True
    assert candidates[2].test_metrics == {}
    assert candidates[2].comparability_key == {}
    assert all(candidate.final_evaluation is None for candidate in candidates)
    assert all(candidate.evaluation_detail.per_class_metrics is None for candidate in candidates)


def test_full_gate_pipeline_is_fail_closed(tmp_path: Path) -> None:
    candidates = load_candidates_from_recovery_report(_write_report(tmp_path))
    policy = GatePolicy(
        expected_preprocessing_contract="pii>features>linearsvc>calibrated_cv_sigmoid:v1",
        expected_dependency_versions={"scikit-learn": "1.7.2"},
    )
    criteria = BusinessAcceptanceCriteria(
        metric_minimums={"f1_macro": 0.5},
    )

    collection = generate_acceptance_report(candidates, policy, criteria)
    payload = collection.to_dict()
    statuses = {report["candidate_id"]: report["status"] for report in payload["reports"]}

    assert statuses["A — synthetic TF-IDF / LinearSVC"] == AcceptanceStatus.REJECTED.value
    assert statuses["B — synthetic calibrated LinearSVC"] == AcceptanceStatus.BLOCKED.value
    assert statuses["C — synthetic lost checkpoint"] == AcceptanceStatus.BLOCKED.value
    assert payload["summary"]["ACCEPTED"] == 0
    assert payload["promotion_performed"] is False
    assert payload["comparison"]["winner_declared"] is False
    assert len(payload["comparison"]["excluded"]) == 3
    assert any(
        "no frozen final-test evaluation record" in reason
        for item in payload["comparison"]["excluded"]
        for reason in item["reasons"]
    )


def test_hash_verification_helper_against_a_real_file(tmp_path: Path) -> None:
    artifact = tmp_path / "model.skops"
    artifact.write_bytes(b"fake-artifact")
    expected = hashlib.sha256(b"fake-artifact").hexdigest()
    payload = _recovery_payload()
    payload["candidates"][1]["artifact"] = {
        "path": str(artifact),
        "available": True,
        "sha256": expected,
        "expected_sha256": expected,
    }
    path = tmp_path / "recovery.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    candidate = load_candidates_from_recovery_report(path)[1]

    assert candidate.artifact.expected_sha256 == expected
    assert verify_artifact_hash(str(candidate.artifact.path), expected) is True
    assert verify_artifact_hash(str(candidate.artifact.path), "0" * 64) is False


def test_gate_cli_generates_a_report_file(tmp_path: Path) -> None:
    from scripts.run_model_acceptance_gate import main

    recovery_report = _write_report(tmp_path)
    output = tmp_path / "acceptance_report.json"
    exit_code = main(
        [
            "--recovery-report",
            str(recovery_report),
            "--minimum-metric",
            "f1_macro=0.5",
            "--output",
            str(output),
        ]
    )
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert payload["summary"]["ACCEPTED"] == 0
    assert payload["promotion_performed"] is False


@pytest.mark.skipif(not _REAL_REPORT.exists(), reason="Chapter 44 report is not present")
def test_real_chapter44_report_loads_without_mutation() -> None:
    candidates = load_candidates_from_recovery_report(_REAL_REPORT)
    collection = generate_acceptance_report(
        candidates,
        GatePolicy(),
        BusinessAcceptanceCriteria(metric_minimums={"f1_macro": 0.5}),
    )
    payload = collection.to_dict()

    assert len(payload["reports"]) == 3
    assert payload["summary"]["ACCEPTED"] == 0
    assert all(report["business_accepted"] is not True for report in payload["reports"])
