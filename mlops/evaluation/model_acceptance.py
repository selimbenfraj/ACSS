"""Official model-acceptance policy for a frozen final evaluation.

This module defines a decision only. It supplies no metric thresholds, approves
no model by itself, and never registers, promotes, deploys, or serves a model.
Every business approval is opt-in, so missing evidence fails closed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Mapping

from mlops.evaluation.acceptance import (
    REQUIRED_CLASSIFICATION_METRICS,
    FinalEvaluationDecision,
    FinalEvaluationEvidence,
    evaluate_final_test_acceptance,
)


@dataclass(frozen=True)
class BusinessAcceptanceCriteria:
    """Business gates supplied by an authorized caller; no implicit approvals."""

    metric_minimums: Mapping[str, float]
    dataset_license_approved: bool = False
    internal_use_only_approved: bool = False
    privacy_review_approved: bool = False
    approver: str = ""
    approval_reference: str = ""

    def validate_policy(self) -> None:
        """Reject malformed or invented threshold policy without changing state."""
        if not isinstance(self.metric_minimums, Mapping) or not self.metric_minimums:
            raise ValueError("At least one explicitly approved metric minimum is required")
        unknown = set(self.metric_minimums) - set(REQUIRED_CLASSIFICATION_METRICS)
        if unknown:
            raise ValueError("Unsupported metric minimums: " + ", ".join(sorted(unknown)))
        for name, minimum in self.metric_minimums.items():
            if (
                isinstance(minimum, bool)
                or not isinstance(minimum, Real)
                or not math.isfinite(minimum)
                or not 0.0 <= minimum <= 1.0
            ):
                raise ValueError(f"approved minimum for {name!r} must be finite and in [0, 1]")


@dataclass(frozen=True)
class ModelAcceptanceDecision:
    """Acceptance result; it is not a promotion or serving authorization."""

    accepted: bool
    reasons: tuple[str, ...]
    evaluation: FinalEvaluationDecision | None


def evaluate_model_acceptance(
    *, evidence: FinalEvaluationEvidence, criteria: BusinessAcceptanceCriteria
) -> ModelAcceptanceDecision:
    """Combine the Chapter 34 technical gate with explicit business approvals."""
    if not isinstance(evidence, FinalEvaluationEvidence):
        raise TypeError("evidence must be FinalEvaluationEvidence")
    if not isinstance(criteria, BusinessAcceptanceCriteria):
        raise TypeError("criteria must be BusinessAcceptanceCriteria")
    criteria.validate_policy()

    evaluation = evaluate_final_test_acceptance(evidence)
    reasons = list(evaluation.reasons)

    if dict(evidence.metric_minimums) != dict(criteria.metric_minimums):
        reasons.append("evidence thresholds differ from the approved business thresholds")
    if evidence.dataset_provenance.strip().casefold() == "synthetic":
        reasons.append("synthetic provenance cannot be officially accepted")
    if not criteria.dataset_license_approved:
        reasons.append("dataset license and usage rights are not approved")
    if not criteria.internal_use_only_approved:
        reasons.append("internal-use-only scope is not approved")
    if not criteria.privacy_review_approved:
        reasons.append("privacy and anonymisation review is not approved")
    if not isinstance(criteria.approver, str) or not criteria.approver.strip():
        reasons.append("an approver is not explicitly identified")
    if (
        not isinstance(criteria.approval_reference, str)
        or not criteria.approval_reference.strip()
    ):
        reasons.append("an approval reference is not supplied")

    return ModelAcceptanceDecision(
        accepted=not reasons, reasons=tuple(reasons), evaluation=evaluation
    )
