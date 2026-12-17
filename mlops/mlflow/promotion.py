"""Evaluation-bound Registry promotion and human approval records."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from enum import Enum
import hashlib
import json
import re
from typing import Any

from mlops.evaluation.acceptance import (
    FinalEvaluationDecision,
    FinalEvaluationEvidence,
    evaluate_final_test_acceptance,
)
from mlops.mlflow import registry
from mlops.mlflow.tracking import validate_safe_metadata


APPROVAL_TAG_PREFIX = "acss.promotion.approval."
HISTORY_TAG_PREFIX = "acss.promotion.history."
DATASET_FINGERPRINT_TAG = "acss.dataset.fingerprint"
COMMIT_SHA_TAG = "acss.code.commit.sha"
PROTOCOL_FINGERPRINT_TAG = "acss.evaluation.protocol.sha256"
EVALUATION_SPLIT_TAG = "acss.evaluation.split"
PROTOCOL_FROZEN_TAG = "acss.evaluation.protocol.frozen"
EVALUATION_COUNT_TAG = "acss.evaluation.count"
TEST_SELECTION_TAG = "acss.evaluation.test_used_for_selection"
TEST_CALIBRATION_TAG = "acss.evaluation.test_used_for_calibration"


class ApprovalDecision(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class PromotionRequest:
    registered_model_name: str
    model_version: str
    evaluation_run_id: str
    acceptance: FinalEvaluationDecision
    dataset_fingerprint: str
    git_commit_sha: str
    protocol_fingerprint: str
    target_alias: str


@dataclass(frozen=True)
class HumanApproval:
    approver: str
    decision: ApprovalDecision
    reason: str
    timestamp: str
    registered_model_name: str
    model_version: str
    evaluation_run_id: str
    acceptance_result: bool
    evaluation_fingerprint: str
    target_alias: str
    previous_alias_version: str | None


@dataclass(frozen=True)
class PromotionResult:
    registered_model_name: str
    model_version: str
    evaluation_run_id: str
    evaluation_fingerprint: str
    target_alias: str
    previous_alias_version: str | None
    status: str


def evaluation_fingerprint(request: PromotionRequest) -> str:
    """Return a stable digest binding one test evaluation to one exact version."""
    _validate_request_shape(request)
    acceptance = request.acceptance
    payload = {
        "model_name": request.registered_model_name,
        "model_version": request.model_version,
        "evaluation_run_id": request.evaluation_run_id,
        "dataset_fingerprint": request.dataset_fingerprint,
        "git_commit_sha": request.git_commit_sha,
        "protocol_fingerprint": request.protocol_fingerprint,
        "evaluation_split": acceptance.evaluation_split,
        "protocol_frozen": acceptance.protocol_frozen,
        "evaluation_count": acceptance.evaluation_count,
        "test_used_for_selection": acceptance.test_used_for_selection,
        "test_used_for_calibration": acceptance.test_used_for_calibration,
        "dataset_provenance": acceptance.dataset_provenance,
        "dataset_version": acceptance.dataset_version,
        "metrics": dict(acceptance.metrics),
        "minimums": dict(acceptance.metric_minimums),
        "acceptance_result": acceptance.accepted,
        "acceptance_reasons": list(acceptance.reasons),
    }
    serialized = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _validate_request_shape(request: PromotionRequest) -> None:
    if not isinstance(request, PromotionRequest):
        raise TypeError("request must be PromotionRequest")
    for name, value in (
        ("registered_model_name", request.registered_model_name),
        ("model_version", request.model_version),
        ("evaluation_run_id", request.evaluation_run_id),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be explicitly supplied")
    if not re.fullmatch(r"[1-9][0-9]*", request.model_version):
        raise ValueError("model_version must be a canonical positive Registry version")
    if request.target_alias not in registry.ALLOWED_ALIASES:
        raise ValueError(f"target_alias must be one of {sorted(registry.ALLOWED_ALIASES)}")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", request.dataset_fingerprint):
        raise ValueError("dataset_fingerprint must be a sha256 digest")
    if not re.fullmatch(r"[0-9a-f]{40,64}", request.git_commit_sha):
        raise ValueError("git_commit_sha must be a full hexadecimal commit SHA")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", request.protocol_fingerprint):
        raise ValueError("protocol_fingerprint must be a sha256 digest")
    if not isinstance(request.acceptance, FinalEvaluationDecision):
        raise TypeError("acceptance must be FinalEvaluationDecision")


def _recompute_acceptance(decision: FinalEvaluationDecision) -> FinalEvaluationDecision:
    evidence = FinalEvaluationEvidence(
        metrics=decision.metrics,
        metric_minimums=decision.metric_minimums,
        dataset_provenance=decision.dataset_provenance,
        dataset_version=decision.dataset_version,
        evaluation_split=decision.evaluation_split,
        protocol_frozen=decision.protocol_frozen,
        evaluation_count=decision.evaluation_count,
        test_used_for_selection=decision.test_used_for_selection,
        test_used_for_calibration=decision.test_used_for_calibration,
        dataset_fingerprint=decision.dataset_fingerprint,
        code_commit_sha=decision.code_commit_sha,
        protocol_fingerprint=decision.protocol_fingerprint,
    )
    return evaluate_final_test_acceptance(evidence)


def _status(value: Any) -> str:
    return str(getattr(value, "name", value)).upper()


def _validate_evaluation(client: Any, request: PromotionRequest):
    _validate_request_shape(request)
    decision = request.acceptance
    recomputed = _recompute_acceptance(decision)
    if recomputed.accepted != decision.accepted or recomputed.reasons != decision.reasons:
        raise ValueError("Chapter 34 acceptance result is inconsistent with its evidence")
    if not decision.accepted:
        raise ValueError("Chapter 34 Acceptance Gate did not pass")
    if (
        decision.evaluation_split != "test"
        or decision.protocol_frozen is not True
        or decision.evaluation_count != 1
        or decision.test_used_for_selection is not False
        or decision.test_used_for_calibration is not False
    ):
        raise ValueError("Final evaluation protocol is incomplete or not frozen")
    if (
        decision.dataset_fingerprint != request.dataset_fingerprint
        or decision.code_commit_sha != request.git_commit_sha
        or decision.protocol_fingerprint != request.protocol_fingerprint
    ):
        raise ValueError("Acceptance evidence fingerprints do not match the promotion request")

    try:
        version = client.get_model_version(
            request.registered_model_name, request.model_version
        )
    except Exception:
        raise ValueError("Registered model version does not exist") from None
    if str(version.name) != request.registered_model_name or str(version.version) != request.model_version:
        raise ValueError("Registry returned a different model version")
    if _status(version.status) != "READY":
        raise ValueError("Registered model version is not READY")
    if (
        str(getattr(version, "run_id", "")) != request.evaluation_run_id
        or version.tags.get(registry.SOURCE_RUN_TAG) != request.evaluation_run_id
    ):
        raise ValueError("Evaluation run does not identify this exact model version")

    try:
        run = client.get_run(request.evaluation_run_id)
    except Exception:
        raise ValueError("Evaluation run does not exist") from None
    if _status(run.info.status) != "FINISHED":
        raise ValueError("Evaluation run is not FINISHED")
    tags = run.data.tags
    required_tags = {
        EVALUATION_SPLIT_TAG: "test",
        PROTOCOL_FROZEN_TAG: "true",
        EVALUATION_COUNT_TAG: "1",
        TEST_SELECTION_TAG: "false",
        TEST_CALIBRATION_TAG: "false",
        DATASET_FINGERPRINT_TAG: request.dataset_fingerprint,
        COMMIT_SHA_TAG: request.git_commit_sha,
        PROTOCOL_FINGERPRINT_TAG: request.protocol_fingerprint,
        "acss.dataset.provenance": decision.dataset_provenance,
        "acss.dataset.version": decision.dataset_version,
    }
    for key, expected in required_tags.items():
        if tags.get(key) != expected:
            raise ValueError(f"Evaluation run metadata is missing or inconsistent: {key}")
    for key in (
        DATASET_FINGERPRINT_TAG,
        COMMIT_SHA_TAG,
        PROTOCOL_FINGERPRINT_TAG,
        "acss.dataset.provenance",
        "acss.dataset.version",
    ):
        if version.tags.get(key) != required_tags[key]:
            raise ValueError(f"Registered version metadata is inconsistent: {key}")

    for metric_name, expected_value in decision.metrics.items():
        recorded = run.data.metrics.get(f"test_{metric_name}")
        if recorded is None or float(recorded) != float(expected_value):
            raise ValueError(f"Evaluation run metric is missing or inconsistent: test_{metric_name}")
    return version, run


def _approval_payload(approval: HumanApproval) -> dict[str, Any]:
    if not isinstance(approval, HumanApproval):
        raise TypeError("approval must be HumanApproval")
    if not isinstance(approval.decision, ApprovalDecision):
        raise ValueError("decision must be APPROVED or REJECTED")
    if not isinstance(approval.acceptance_result, bool):
        raise ValueError("acceptance_result must be boolean")
    if not isinstance(approval.timestamp, str):
        raise ValueError("timestamp must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(approval.timestamp.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("timestamp must be an ISO-8601 timestamp") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp must include a timezone")
    for field in ("approver", "reason", "registered_model_name", "model_version", "evaluation_run_id", "target_alias"):
        value = getattr(approval, field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be explicitly supplied")
        validate_safe_metadata(field, value)
    if approval.previous_alias_version is not None and not re.fullmatch(
        r"[1-9][0-9]*", approval.previous_alias_version
    ):
        raise ValueError("previous_alias_version must be a canonical Registry version")
    return asdict(approval) | {"decision": approval.decision.value}


def _validate_approval(
    request: PromotionRequest,
    approval: HumanApproval,
    fingerprint: str,
    previous_alias_version: str | None,
) -> dict[str, Any]:
    payload = _approval_payload(approval)
    bindings = {
        "registered_model_name": request.registered_model_name,
        "model_version": request.model_version,
        "evaluation_run_id": request.evaluation_run_id,
        "evaluation_fingerprint": fingerprint,
        "target_alias": request.target_alias,
        "previous_alias_version": previous_alias_version,
        "acceptance_result": request.acceptance.accepted,
    }
    for key, expected in bindings.items():
        if payload.get(key) != expected:
            raise ValueError(f"Human approval is not bound to this promotion: {key}")
    return payload


def _version_signature(version: Any) -> tuple[Any, ...]:
    keys = (
        registry.SOURCE_RUN_TAG,
        DATASET_FINGERPRINT_TAG,
        COMMIT_SHA_TAG,
        PROTOCOL_FINGERPRINT_TAG,
        "acss.dataset.provenance",
        "acss.dataset.version",
    )
    return (
        str(version.name),
        str(version.version),
        _status(version.status),
        str(getattr(version, "run_id", "")),
        str(getattr(version, "source", "")),
        tuple((key, version.tags.get(key)) for key in keys),
    )


def _write_history(
    client: Any,
    model_name: str,
    version: str,
    event_id: str,
    state: str,
    record: dict[str, Any],
) -> None:
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    validate_safe_metadata("promotion_history", record)
    client.set_model_version_tag(
        model_name,
        version,
        f"{HISTORY_TAG_PREFIX}{event_id}.{state.casefold()}",
        encoded,
    )


def record_human_approval(
    request: PromotionRequest,
    approval: HumanApproval,
    *,
    client: Any,
) -> str:
    """Persist an APPROVED or REJECTED decision without changing an alias."""
    version, _ = _validate_evaluation(client, request)
    fingerprint = evaluation_fingerprint(request)
    current_alias = registry._get_alias_version(client, request.registered_model_name, request.target_alias)
    payload = _validate_approval(request, approval, fingerprint, current_alias)
    event_id = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    key = f"{APPROVAL_TAG_PREFIX}{event_id}"
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    existing = version.tags.get(key)
    if existing is not None and existing != encoded:
        raise ValueError("A different approval is already recorded for this decision")
    if existing is None:
        validate_safe_metadata("promotion_approval", payload)
        client.set_model_version_tag(
            request.registered_model_name, request.model_version, key, encoded
        )
    approval_event = {
        "action": "human_approval",
        "approval_tag": key,
        "decision": approval.decision.value,
        "evaluation_fingerprint": fingerprint,
        "evaluation_run_id": request.evaluation_run_id,
        "model_name": request.registered_model_name,
        "model_version": request.model_version,
        "status": approval.decision.value,
        "timestamp": approval.timestamp,
    }
    _write_history(
        client,
        request.registered_model_name,
        request.model_version,
        event_id,
        "decision",
        approval_event,
    )
    return key


def verify_promoted_champion_for_serving(
    client: Any,
    registered_model_name: str,
    model_version: str,
    *,
    registered_version: Any | None = None,
) -> None:
    """Require the exact READY version to be the currently promoted champion.

    This verifies the Chapter 35 approval/history binding before serving. It
    does not authenticate the approver or make mutable Registry tags tamper
    proof; those remain external governance responsibilities.
    """
    if not registered_model_name or not re.fullmatch(r"[1-9][0-9]*", model_version):
        raise ValueError("A registered model name and canonical version are required")
    version = registered_version or client.get_model_version(
        registered_model_name, model_version
    )
    if (
        str(version.name) != registered_model_name
        or str(version.version) != model_version
        or _status(version.status) != "READY"
    ):
        raise ValueError("The requested serving version is not READY")
    if str(version.tags.get("acss.dataset.provenance", "")).casefold() == "synthetic":
        raise ValueError("Synthetic model versions are not eligible for production serving")
    if registry._get_alias_version(client, registered_model_name, "champion") != model_version:
        raise ValueError("The requested version is not the currently promoted champion")

    tags = version.tags
    for key in (DATASET_FINGERPRINT_TAG, COMMIT_SHA_TAG, PROTOCOL_FINGERPRINT_TAG):
        if not isinstance(tags.get(key), str) or not tags[key]:
            raise ValueError("The promoted version is missing evaluation fingerprints")

    for key, encoded in tags.items():
        if not key.startswith(HISTORY_TAG_PREFIX) or not key.endswith(".completed"):
            continue
        try:
            event = json.loads(encoded)
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(event, dict):
            continue
        if (
            event.get("action") != "promotion"
            or event.get("alias") != "champion"
            or event.get("status") != "COMPLETED"
            or event.get("model_name") != registered_model_name
            or event.get("model_version") != model_version
            or event.get("dataset_fingerprint") != tags.get(DATASET_FINGERPRINT_TAG)
            or event.get("git_commit_sha") != tags.get(COMMIT_SHA_TAG)
            or event.get("protocol_fingerprint") != tags.get(PROTOCOL_FINGERPRINT_TAG)
        ):
            continue
        evidence_payload = event.get("acceptance_evidence")
        if not isinstance(evidence_payload, dict):
            continue
        try:
            evidence = FinalEvaluationEvidence(
                metrics=evidence_payload["metrics"],
                metric_minimums=evidence_payload["metric_minimums"],
                dataset_provenance=evidence_payload["dataset_provenance"],
                dataset_version=evidence_payload["dataset_version"],
                evaluation_split=evidence_payload["evaluation_split"],
                protocol_frozen=evidence_payload["protocol_frozen"],
                evaluation_count=evidence_payload["evaluation_count"],
                test_used_for_selection=evidence_payload["test_used_for_selection"],
                test_used_for_calibration=evidence_payload["test_used_for_calibration"],
                dataset_fingerprint=event["dataset_fingerprint"],
                code_commit_sha=event["git_commit_sha"],
                protocol_fingerprint=event["protocol_fingerprint"],
            )
            decision = evaluate_final_test_acceptance(evidence)
            reconstructed = PromotionRequest(
                registered_model_name=registered_model_name,
                model_version=model_version,
                evaluation_run_id=event["evaluation_run_id"],
                acceptance=decision,
                dataset_fingerprint=event["dataset_fingerprint"],
                git_commit_sha=event["git_commit_sha"],
                protocol_fingerprint=event["protocol_fingerprint"],
                target_alias="champion",
            )
            if (
                not decision.accepted
                or evaluation_fingerprint(reconstructed)
                != event.get("evaluation_fingerprint")
            ):
                continue
            run = client.get_run(event["evaluation_run_id"])
            if _status(run.info.status) != "FINISHED":
                continue
            expected_run_tags = {
                EVALUATION_SPLIT_TAG: "test",
                PROTOCOL_FROZEN_TAG: "true",
                EVALUATION_COUNT_TAG: "1",
                TEST_SELECTION_TAG: "false",
                TEST_CALIBRATION_TAG: "false",
                DATASET_FINGERPRINT_TAG: event["dataset_fingerprint"],
                COMMIT_SHA_TAG: event["git_commit_sha"],
                PROTOCOL_FINGERPRINT_TAG: event["protocol_fingerprint"],
                "acss.dataset.provenance": decision.dataset_provenance,
                "acss.dataset.version": decision.dataset_version,
            }
            if any(
                run.data.tags.get(name) != value
                for name, value in expected_run_tags.items()
            ):
                continue
            if any(
                tags.get(name) != value
                for name, value in (
                    ("acss.dataset.provenance", decision.dataset_provenance),
                    ("acss.dataset.version", decision.dataset_version),
                )
            ):
                continue
            if any(
                run.data.metrics.get(f"test_{name}") is None
                or float(run.data.metrics[f"test_{name}"]) != float(value)
                for name, value in decision.metrics.items()
            ):
                continue
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            continue
        expected_event_id = hashlib.sha256(
            f"{event.get('evaluation_fingerprint')}:{event.get('alias')}:{event.get('approval_tag')}".encode()
        ).hexdigest()
        if key != f"{HISTORY_TAG_PREFIX}{expected_event_id}.completed":
            continue
        approval_key = event.get("approval_tag")
        if not isinstance(approval_key, str) or not approval_key.startswith(APPROVAL_TAG_PREFIX):
            continue
        encoded_approval = tags.get(approval_key)
        try:
            approval = json.loads(encoded_approval) if encoded_approval else None
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(approval, dict):
            continue
        approval_digest = hashlib.sha256(
            json.dumps(approval, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if (
            approval_key != f"{APPROVAL_TAG_PREFIX}{approval_digest}"
            or approval.get("decision") != ApprovalDecision.APPROVED.value
            or approval.get("acceptance_result") is not True
            or approval.get("registered_model_name") != registered_model_name
            or approval.get("model_version") != model_version
            or approval.get("evaluation_run_id") != event.get("evaluation_run_id")
            or approval.get("evaluation_fingerprint") != event.get("evaluation_fingerprint")
            or approval.get("target_alias") != "champion"
            or approval.get("previous_alias_version") != event.get("previous_alias_version")
            or not isinstance(approval.get("approver"), str)
            or not approval["approver"].strip()
            or not isinstance(approval.get("reason"), str)
            or not approval["reason"].strip()
        ):
            continue
        try:
            timestamp = datetime.fromisoformat(approval["timestamp"].replace("Z", "+00:00"))
        except (AttributeError, TypeError, ValueError):
            continue
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            continue
        return
    raise ValueError("No valid Chapter 35 champion promotion record authorizes this version")


def promote_approved_version(
    request: PromotionRequest,
    approval: HumanApproval,
    *,
    client: Any,
) -> PromotionResult:
    """Revalidate exact evaluation/approval evidence, then perform one alias transition."""
    version, _ = _validate_evaluation(client, request)
    if not request.acceptance.accepted:
        raise ValueError("Chapter 34 Acceptance Gate did not pass")
    fingerprint = evaluation_fingerprint(request)
    previous_alias = registry._get_alias_version(
        client, request.registered_model_name, request.target_alias
    )
    _validate_approval(request, approval, fingerprint, previous_alias)
    if approval.decision is ApprovalDecision.REJECTED:
        record_human_approval(request, approval, client=client)
        raise PermissionError("Human approval rejected this promotion")
    if approval.decision is not ApprovalDecision.APPROVED:
        raise ValueError("Promotion requires an APPROVED human decision")
    if not request.acceptance.accepted:
        raise ValueError("Human approval cannot override a failed Acceptance Gate")
    if request.target_alias == "champion" and request.acceptance.dataset_provenance.casefold() == "synthetic":
        raise ValueError("Synthetic evaluations cannot promote a champion")

    approval_tag = record_human_approval(request, approval, client=client)
    event_material = f"{fingerprint}:{request.target_alias}:{approval_tag}"
    event_id = hashlib.sha256(event_material.encode()).hexdigest()
    event = {
        "action": "promotion",
        "alias": request.target_alias,
        "approval_tag": approval_tag,
        "approver": approval.approver,
        "decision": approval.decision.value,
        "acceptance_evidence": {
            "metrics": dict(request.acceptance.metrics),
            "metric_minimums": dict(request.acceptance.metric_minimums),
            "dataset_provenance": request.acceptance.dataset_provenance,
            "dataset_version": request.acceptance.dataset_version,
            "evaluation_split": request.acceptance.evaluation_split,
            "protocol_frozen": request.acceptance.protocol_frozen,
            "evaluation_count": request.acceptance.evaluation_count,
            "test_used_for_selection": request.acceptance.test_used_for_selection,
            "test_used_for_calibration": request.acceptance.test_used_for_calibration,
        },
        "dataset_fingerprint": request.dataset_fingerprint,
        "git_commit_sha": request.git_commit_sha,
        "evaluation_fingerprint": fingerprint,
        "evaluation_run_id": request.evaluation_run_id,
        "model_name": request.registered_model_name,
        "model_version": request.model_version,
        "previous_alias_version": previous_alias,
        "protocol_fingerprint": request.protocol_fingerprint,
        "reason": approval.reason,
        "status": "PREPARED",
        "timestamp": approval.timestamp,
    }
    _write_history(client, request.registered_model_name, request.model_version, event_id, "prepared", event)

    current = client.get_model_version(request.registered_model_name, request.model_version)
    if _version_signature(current) != _version_signature(version):
        event["status"] = "REJECTED_VERSION_CHANGED"
        _write_history(client, request.registered_model_name, request.model_version, event_id, "failed", event)
        raise ValueError("Registered model version changed after eligibility validation")
    latest_alias = registry._get_alias_version(client, request.registered_model_name, request.target_alias)
    if latest_alias != previous_alias:
        event["status"] = "REJECTED_ALIAS_CHANGED"
        _write_history(client, request.registered_model_name, request.model_version, event_id, "failed", event)
        raise ValueError("Target alias changed after eligibility validation")

    try:
        registry._apply_alias_transition(
            client,
            request.registered_model_name,
            request.model_version,
            request.target_alias,
        )
        event["status"] = "COMPLETED"
        _write_history(
            client,
            request.registered_model_name,
            request.model_version,
            event_id,
            "completed",
            event,
        )
    except Exception:
        event["status"] = "FAILED_PARTIAL_OR_UNKNOWN"
        try:
            _write_history(client, request.registered_model_name, request.model_version, event_id, "failed", event)
        except Exception:
            pass
        raise
    return PromotionResult(
        registered_model_name=request.registered_model_name,
        model_version=request.model_version,
        evaluation_run_id=request.evaluation_run_id,
        evaluation_fingerprint=fingerprint,
        target_alias=request.target_alias,
        previous_alias_version=previous_alias,
        status="COMPLETED",
    )
