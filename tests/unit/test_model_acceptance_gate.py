"""Unit tests for the fail-closed Chapter 45 acceptance gate.

All fixtures are synthetic. They are not business thresholds and do not
represent an approval of any real ACSS candidate.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib

import pytest

from mlops.evaluation.acceptance import FinalEvaluationEvidence
from mlops.evaluation.model_acceptance import BusinessAcceptanceCriteria
from mlops.evaluation.model_acceptance_gate import (
    AcceptanceStatus,
    ArtifactEvidence,
    CandidateMetadata,
    DependencyEvidence,
    EvaluationDetail,
    FindingSeverity,
    GatePolicy,
    OperationalEvidence,
    PreprocessingEvidence,
    compare_candidates,
    evaluate_candidate,
    generate_acceptance_report,
    verify_artifact_hash,
)

_PREPROCESSING_CONTRACT = "pii>features>linearsvc>calibrated_cv_sigmoid:v1"
_MINIMUMS = {
    "accuracy": 0.5,
    "precision_macro": 0.5,
    "recall_macro": 0.5,
    "f1_macro": 0.5,
    "f1_weighted": 0.5,
}
_METRICS = {name: 0.75 for name in _MINIMUMS}
_COMPARABILITY_KEY = {
    "dataset_version": "synthetic-v1",
    "dataset_fingerprint": "sha256:" + "a" * 64,
    "task": "synthetic_task",
    "protocol_fingerprint": "sha256:" + "b" * 64,
    "evaluation_split": "test",
}


def _evidence(**overrides: object) -> FinalEvaluationEvidence:
    values = {
        "metrics": dict(_METRICS),
        "metric_minimums": dict(_MINIMUMS),
        "dataset_provenance": "synthetic-fixture-provenance",
        "dataset_version": "synthetic-v1",
        "evaluation_split": "test",
        "protocol_frozen": True,
        "evaluation_count": 1,
        "test_used_for_selection": False,
        "test_used_for_calibration": False,
        "dataset_fingerprint": "sha256:" + "a" * 64,
        "code_commit_sha": "c" * 40,
        "protocol_fingerprint": "sha256:" + "b" * 64,
    }
    values.update(overrides)
    return FinalEvaluationEvidence(**values)


def _criteria(**overrides: object) -> BusinessAcceptanceCriteria:
    values = {
        "metric_minimums": dict(_MINIMUMS),
        "dataset_license_approved": True,
        "internal_use_only_approved": True,
        "privacy_review_approved": True,
        "approver": "synthetic-test-approver",
        "approval_reference": "synthetic-test-reference",
    }
    values.update(overrides)
    return BusinessAcceptanceCriteria(**values)


def _policy(**overrides: object) -> GatePolicy:
    values = {
        "expected_preprocessing_contract": _PREPROCESSING_CONTRACT,
        "expected_dependency_versions": {"scikit-learn": "1.7.2", "skops": "0.16.0"},
        "reference_comparability_key": dict(_COMPARABILITY_KEY),
    }
    values.update(overrides)
    return GatePolicy(**values)


def _candidate(**overrides: object) -> CandidateMetadata:
    values = {
        "candidate_id": "synthetic-candidate-A",
        "architecture": "SyntheticLinearSVC",
        "task": "synthetic_task",
        "preprocessing": PreprocessingEvidence(
            contract=_PREPROCESSING_CONTRACT,
            steps=("pii", "features", "classifier"),
            verified_from_artifact=True,
        ),
        "artifact": ArtifactEvidence(
            available=True,
            serialization_format="skops",
            expected_sha256="d" * 64,
            observed_sha256="d" * 64,
            signature_present=True,
            input_example_present=True,
        ),
        "dependencies": DependencyEvidence(
            versions={"scikit-learn": "1.7.2", "skops": "0.16.0"}
        ),
        "operational": OperationalEvidence(
            load_time_seconds=0.2,
            inference_latency_ms=5.0,
            memory_mb=128.0,
            deterministic_inference=True,
            error_behavior_documented=True,
            api_compatible=True,
            monitoring_compatible=True,
        ),
        "evaluation_detail": EvaluationDetail(
            per_class_metrics={"Change": {"precision": 0.7, "recall": 0.7, "f1": 0.7}},
            confusion_matrix=((5, 0), (0, 5)),
            calibration_metrics={"log_loss": 0.4, "brier": 0.2},
            probabilities_available=True,
            mlflow_verified=True,
        ),
        "validation_metrics": dict(_METRICS),
        "test_metrics": dict(_METRICS),
        "limitations": ("synthetic-fixture",),
        "final_evaluation": _evidence(),
        "comparability_key": dict(_COMPARABILITY_KEY),
    }
    values.update(overrides)
    return CandidateMetadata(**values)


def _codes(report: object) -> set[str]:
    return {finding.code for finding in report.findings}


def test_valid_candidate_is_accepted_with_complete_synthetic_evidence() -> None:
    report = evaluate_candidate(_candidate(), _policy(), _criteria())

    assert report.status is AcceptanceStatus.ACCEPTED
    assert report.business_accepted is True
    assert report.business_reasons == ()
    assert not any(
        finding.severity
        in (FindingSeverity.BLOCKER, FindingSeverity.REJECTION, FindingSeverity.REVIEW)
        for finding in report.findings
    )


def test_missing_required_metrics_blocks() -> None:
    candidate = _candidate(test_metrics={"accuracy": 0.75})

    report = evaluate_candidate(candidate, _policy(), _criteria())

    assert report.status is AcceptanceStatus.BLOCKED
    assert "REQUIRED_METRICS_MISSING" in _codes(report)
    assert report.business_accepted is None


def test_invalid_artifact_hash_rejects() -> None:
    candidate = _candidate(
        artifact=ArtifactEvidence(
            available=True,
            serialization_format="skops",
            expected_sha256="d" * 64,
            observed_sha256="e" * 64,
            signature_present=True,
            input_example_present=True,
        )
    )

    report = evaluate_candidate(candidate, _policy(), _criteria())

    assert report.status is AcceptanceStatus.REJECTED
    assert "ARTIFACT_HASH_MISMATCH" in _codes(report)


def test_incompatible_preprocessing_rejects() -> None:
    candidate = _candidate(
        preprocessing=PreprocessingEvidence(contract="pii>tfidf>classifier:v1")
    )

    report = evaluate_candidate(candidate, _policy(), _criteria())

    assert report.status is AcceptanceStatus.REJECTED
    assert "PREPROCESSING_CONTRACT_MISMATCH" in _codes(report)


def test_incompatible_dependency_versions_reject() -> None:
    candidate = _candidate(
        dependencies=DependencyEvidence(
            versions={"scikit-learn": "1.5.0", "skops": "0.16.0"}
        )
    )

    report = evaluate_candidate(candidate, _policy(), _criteria())

    assert report.status is AcceptanceStatus.REJECTED
    assert "DEPENDENCY_VERSION_MISMATCH" in _codes(report)


def test_missing_model_signature_blocks() -> None:
    candidate = _candidate(
        artifact=ArtifactEvidence(
            available=True,
            serialization_format="skops",
            expected_sha256="d" * 64,
            observed_sha256="d" * 64,
            signature_present=False,
            input_example_present=True,
        )
    )

    report = evaluate_candidate(candidate, _policy(), _criteria())

    assert report.status is AcceptanceStatus.BLOCKED
    assert "MODEL_SIGNATURE_MISSING" in _codes(report)
    assert "model signature" in report.missing_evidence


def test_missing_business_thresholds_blocks() -> None:
    report = evaluate_candidate(_candidate(), _policy(), _criteria(metric_minimums={}))

    assert report.status is AcceptanceStatus.BLOCKED
    assert "BUSINESS_THRESHOLDS_MISSING" in _codes(report)


def test_missing_business_approvals_block() -> None:
    report = evaluate_candidate(
        _candidate(),
        _policy(),
        _criteria(
            dataset_license_approved=False,
            approver="",
            approval_reference="",
        ),
    )

    assert report.status is AcceptanceStatus.BLOCKED
    assert report.business_accepted is False
    assert any("license" in reason for reason in report.business_reasons)


def test_rejected_candidate_for_failed_technical_gate() -> None:
    candidate = _candidate(final_evaluation=_evidence(evaluation_count=2))

    report = evaluate_candidate(candidate, _policy(), _criteria())

    assert report.status is AcceptanceStatus.REJECTED
    assert report.business_accepted is False
    assert any("exactly once" in reason for reason in report.business_reasons)


def test_blocked_candidate_for_unavailable_artifact() -> None:
    candidate = _candidate(
        artifact=ArtifactEvidence(
            available=False,
            serialization_format="skops",
        )
    )

    report = evaluate_candidate(candidate, _policy(), _criteria())

    assert report.status is AcceptanceStatus.BLOCKED
    assert "ARTIFACT_UNAVAILABLE" in _codes(report)


def test_untrusted_serialization_format_rejects() -> None:
    candidate = _candidate(
        artifact=ArtifactEvidence(
            available=True,
            serialization_format="joblib",
            expected_sha256="d" * 64,
            observed_sha256="d" * 64,
            signature_present=True,
            input_example_present=False,
            trusted_format=False,
        )
    )

    report = evaluate_candidate(candidate, _policy(), _criteria())

    assert report.status is AcceptanceStatus.REJECTED
    assert "UNTRUSTED_ARTIFACT_FORMAT" in _codes(report)


def test_incomparable_evaluation_evidence_needs_review() -> None:
    policy = _policy(
        reference_comparability_key={**_COMPARABILITY_KEY, "dataset_version": "other-v1"}
    )

    report = evaluate_candidate(_candidate(), policy, _criteria())

    assert report.status is AcceptanceStatus.NEEDS_REVIEW
    assert "INCOMPARABLE_EVALUATION_EVIDENCE" in _codes(report)
    assert report.business_accepted is True


def test_documented_only_metrics_need_review() -> None:
    candidate = _candidate(
        evaluation_detail=EvaluationDetail(
            calibration_metrics={"log_loss": 0.4, "brier": 0.2},
            probabilities_available=True,
            mlflow_verified=True,
            documented_only_metrics=("test_brier_multiclass",),
        )
    )

    report = evaluate_candidate(candidate, _policy(), _criteria())

    assert report.status is AcceptanceStatus.NEEDS_REVIEW
    assert "DOCUMENTED_ONLY_METRICS" in _codes(report)


def test_report_generation_and_comparability_grouping() -> None:
    candidate_a = _candidate()
    candidate_b = replace(
        candidate_a,
        candidate_id="synthetic-candidate-B",
        comparability_key={**_COMPARABILITY_KEY, "dataset_version": "other-v1"},
    )
    collection = generate_acceptance_report(
        [candidate_a, candidate_b], _policy(), _criteria()
    )
    payload = collection.to_dict()

    assert payload["comparison"]["winner_declared"] is False
    assert payload["promotion_performed"] is False
    assert payload["summary"]["ACCEPTED"] == 1
    assert payload["comparison"]["comparable_ids"] == ["synthetic-candidate-A"]
    assert payload["comparison"]["excluded"][0]["candidate_id"] == "synthetic-candidate-B"
    first_report = payload["reports"][0]
    assert first_report["status"] == "ACCEPTED"
    assert all(
        finding["severity"] in {"REJECTION", "BLOCKER", "REVIEW", "INFO"}
        for finding in first_report["findings"]
    )


def test_comparison_excludes_validation_only_candidate() -> None:
    validation_only = _candidate(
        candidate_id="validation-only",
        test_metrics={},
        comparability_key={},
    )

    comparison = compare_candidates([_candidate(), validation_only])

    assert comparison.comparable_ids == ("synthetic-candidate-A",)
    assert comparison.excluded[0].candidate_id == "validation-only"
    assert any("no test metrics" in reason for reason in comparison.excluded[0].reasons)


def test_verify_artifact_hash_reads_file_without_modification(tmp_path) -> None:
    artifact = tmp_path / "model.skops"
    artifact.write_bytes(b"synthetic-artifact-bytes")
    expected = hashlib.sha256(b"synthetic-artifact-bytes").hexdigest()

    assert verify_artifact_hash(artifact, expected) is True
    assert verify_artifact_hash(artifact, "0" * 64) is False
    assert verify_artifact_hash(tmp_path / "missing.skops", expected) is False
    assert verify_artifact_hash(artifact, "not-a-hash") is False


def test_gate_recomputes_hash_when_policy_requests_it(tmp_path) -> None:
    artifact = tmp_path / "model.skops"
    artifact.write_bytes(b"verified-bytes")
    expected = hashlib.sha256(b"verified-bytes").hexdigest()
    candidate = _candidate(
        artifact=ArtifactEvidence(
            available=True,
            serialization_format="skops",
            expected_sha256=expected,
            observed_sha256="f" * 64,
            signature_present=True,
            input_example_present=True,
            path=str(artifact),
        )
    )

    report = evaluate_candidate(candidate, _policy(verify_artifact_files=True), _criteria())

    assert report.status is AcceptanceStatus.ACCEPTED
    assert "ARTIFACT_HASH_MISMATCH" not in _codes(report)


@pytest.mark.parametrize(
    "policy",
    [
        GatePolicy(trusted_artifact_formats=()),
        GatePolicy(expected_dependency_versions={"": "1.0"}),
    ],
)
def test_invalid_policy_is_rejected(policy: GatePolicy) -> None:
    with pytest.raises(ValueError):
        evaluate_candidate(_candidate(), policy, _criteria())


def test_wrong_argument_types_raise() -> None:
    with pytest.raises(TypeError):
        evaluate_candidate("not-a-candidate", _policy(), _criteria())  # type: ignore[arg-type]
