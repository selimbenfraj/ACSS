"""Fail-closed tests for the Chapter 45 model-acceptance policy."""

from __future__ import annotations

import pytest

from mlops.evaluation.acceptance import FinalEvaluationEvidence
from mlops.evaluation.model_acceptance import (
    BusinessAcceptanceCriteria,
    evaluate_model_acceptance,
)


# Synthetic test fixtures only. These are not approved business thresholds.
_SYNTHETIC_MINIMUMS = {
    "accuracy": 0.5,
    "precision_macro": 0.5,
    "recall_macro": 0.5,
    "f1_macro": 0.5,
    "f1_weighted": 0.5,
}
_SYNTHETIC_METRICS = {name: 0.75 for name in _SYNTHETIC_MINIMUMS}


def _evidence(**overrides: object) -> FinalEvaluationEvidence:
    values = {
        "metrics": dict(_SYNTHETIC_METRICS),
        "metric_minimums": dict(_SYNTHETIC_MINIMUMS),
        "dataset_provenance": "test-fixture-provenance",
        "dataset_version": "synthetic-v1",
        "evaluation_split": "test",
        "protocol_frozen": True,
        "evaluation_count": 1,
        "test_used_for_selection": False,
        "test_used_for_calibration": False,
    }
    values.update(overrides)
    return FinalEvaluationEvidence(**values)


def _criteria(**overrides: object) -> BusinessAcceptanceCriteria:
    values = {
        "metric_minimums": dict(_SYNTHETIC_MINIMUMS),
        "dataset_license_approved": True,
        "internal_use_only_approved": True,
        "privacy_review_approved": True,
        "approver": "synthetic-test-approver",
        "approval_reference": "synthetic-test-reference",
    }
    values.update(overrides)
    return BusinessAcceptanceCriteria(**values)


def test_acceptance_is_fail_closed_without_business_approvals() -> None:
    decision = evaluate_model_acceptance(
        evidence=_evidence(),
        criteria=_criteria(
            dataset_license_approved=False,
            internal_use_only_approved=False,
            privacy_review_approved=False,
            approver="",
            approval_reference="",
        ),
    )

    assert decision.accepted is False
    assert decision.evaluation is not None
    assert decision.evaluation.accepted is True
    assert any("license" in reason for reason in decision.reasons)
    assert any("internal-use" in reason for reason in decision.reasons)
    assert any("privacy" in reason for reason in decision.reasons)
    assert any("approver" in reason for reason in decision.reasons)
    assert any("approval reference" in reason for reason in decision.reasons)


def test_acceptance_requires_explicit_metric_minimums() -> None:
    with pytest.raises(ValueError, match="approved metric minimum"):
        _criteria(metric_minimums={}).validate_policy()

    with pytest.raises(ValueError, match="Unsupported metric minimums"):
        _criteria(metric_minimums={"invented_metric": 0.5}).validate_policy()


def test_acceptance_with_complete_synthetic_evidence_and_approvals() -> None:
    decision = evaluate_model_acceptance(evidence=_evidence(), criteria=_criteria())

    assert decision.accepted is True
    assert decision.reasons == ()
    assert decision.evaluation is not None
    assert decision.evaluation.accepted is True


def test_acceptance_rejects_when_technical_gate_fails() -> None:
    decision = evaluate_model_acceptance(
        evidence=_evidence(evaluation_count=2), criteria=_criteria()
    )

    assert decision.accepted is False
    assert any("exactly once" in reason for reason in decision.reasons)


def test_acceptance_rejects_threshold_mismatch_between_evidence_and_policy() -> None:
    decision = evaluate_model_acceptance(
        evidence=_evidence(metric_minimums={"f1_macro": 0.6}), criteria=_criteria()
    )

    assert decision.accepted is False
    assert any("thresholds differ" in reason for reason in decision.reasons)


def test_acceptance_rejects_synthetic_provenance() -> None:
    decision = evaluate_model_acceptance(
        evidence=_evidence(dataset_provenance="synthetic"), criteria=_criteria()
    )

    assert decision.accepted is False
    assert any("synthetic provenance" in reason for reason in decision.reasons)
