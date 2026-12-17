"""Controlled champion promotion and rollback with auditable evidence.

Every operation requires an injected Registry client and explicit authorization.
This module never constructs a client from the environment, never chooses the
latest version, and never deletes a model version. A promotion is attempted only
for a candidate whose Chapter 45 acceptance report says ``ACCEPTED`` and whose
artifact, contract, and dependency checks have already passed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Callable, Mapping

from mlops.evaluation.acceptance import FinalEvaluationDecision
from mlops.mlflow import promotion, registry
from mlops.mlflow.recovery import sha256_file
from mlops.mlflow.tracking import validate_safe_metadata


AUDIT_TAG_PREFIX = "acss.champion.audit."
_VERSION_PATTERN = re.compile(r"[1-9][0-9]*\Z")
_HASH_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


class PromotionValidationError(ValueError):
    """Eligibility or protocol validation failed; no alias was changed."""


class PromotionAuthorizationError(PermissionError):
    """An explicit, authorized promotion confirmation was not supplied."""


class NoEligibleCandidateError(PromotionValidationError):
    """No Chapter 45 candidate has an ACCEPTED acceptance report."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _event_id(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _require_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PromotionValidationError(f"{name} must be explicitly supplied")
    return value.strip()


@dataclass(frozen=True)
class ChampionCandidate:
    """One exact candidate version, bound to a Chapter 45 acceptance report."""

    registered_model_name: str
    model_version: str
    acceptance_report_reference: str
    acceptance_status: str
    evaluation: FinalEvaluationDecision
    evaluation_run_id: str
    dataset_fingerprint: str
    git_commit_sha: str
    protocol_fingerprint: str
    expected_artifact_sha256: str
    observed_artifact_sha256: str | None = None
    artifact_path: str | None = None
    contract_compatible: bool = False
    dependencies_compatible: bool = False
    signature_verified: bool = False
    target_alias: str = "champion"

    def validate(self, *, verify_file: bool = False) -> tuple[str, ...]:
        """Return all eligibility problems; an empty tuple means eligible."""
        problems: list[str] = []
        if not self.registered_model_name or not self.registered_model_name.strip():
            problems.append("a registered model name is required")
        if not _VERSION_PATTERN.fullmatch(str(self.model_version)):
            problems.append("an explicit canonical model version is required")
        if self.acceptance_status != "ACCEPTED":
            problems.append(f"acceptance status is {self.acceptance_status!r}, not 'ACCEPTED'")
        if not self.acceptance_report_reference or not self.acceptance_report_reference.strip():
            problems.append("an acceptance report reference is required")
        if not isinstance(self.evaluation, FinalEvaluationDecision) or not self.evaluation.accepted:
            problems.append("the bound evaluation decision did not pass")
        if self.target_alias not in registry.ALLOWED_ALIASES:
            problems.append("the target alias is not allowed")
        if not _HASH_PATTERN.fullmatch(str(self.expected_artifact_sha256).casefold()):
            problems.append("the expected artifact SHA-256 is invalid")
        observed = self.observed_artifact_sha256
        if verify_file and self.artifact_path:
            try:
                observed = sha256_file(self.artifact_path)
            except OSError:
                observed = None
        if observed is None:
            problems.append("no observed artifact SHA-256 is available")
        elif str(observed).strip().casefold() != str(self.expected_artifact_sha256).strip().casefold():
            problems.append("artifact SHA-256 does not match the expected digest")
        if not self.signature_verified:
            problems.append("the model signature was not verified")
        if not self.contract_compatible:
            problems.append("the model contract is not compatible")
        if not self.dependencies_compatible:
            problems.append("the dependency versions are not compatible")
        return tuple(problems)


@dataclass(frozen=True)
class PromotionAuthorization:
    """Explicit human confirmation; there is no implicit or default approval."""

    approver: str
    reason: str
    approval_reference: str
    confirm: bool = False

    def validate(self) -> None:
        if self.confirm is not True:
            raise PromotionAuthorizationError("explicit confirmation is required")
        for name in ("approver", "reason", "approval_reference"):
            value = _require_text(name, getattr(self, name))
            validate_safe_metadata(name, value)


@dataclass(frozen=True)
class PromotionPlan:
    """A read-only description of the exact change that would be applied."""

    candidate: ChampionCandidate
    request: promotion.PromotionRequest
    previous_champion: str | None
    evaluation_fingerprint: str
    proposed_alias_change: Mapping[str, str | None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "registered_model_name": self.candidate.registered_model_name,
            "model_version": self.candidate.model_version,
            "previous_champion": self.previous_champion,
            "proposed_alias_change": dict(self.proposed_alias_change),
            "acceptance_report_reference": self.candidate.acceptance_report_reference,
            "acceptance_status": self.candidate.acceptance_status,
            "evaluation_fingerprint": self.evaluation_fingerprint,
            "artifact_sha256": self.candidate.expected_artifact_sha256.casefold(),
            "contract_compatible": self.candidate.contract_compatible,
            "dependencies_compatible": self.candidate.dependencies_compatible,
        }


@dataclass(frozen=True)
class PromotionAuditReport:
    """Aggregate, path-free audit record for one promotion or rollback."""

    action: str
    status: str
    model_name: str
    model_version: str
    previous_version: str | None
    new_version: str | None
    reason: str
    approver: str
    approval_reference: str
    acceptance_report_reference: str | None
    artifact_integrity: str
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "status": self.status,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "previous_version": self.previous_version,
            "new_version": self.new_version,
            "reason": self.reason,
            "approver": self.approver,
            "approval_reference": self.approval_reference,
            "acceptance_report_reference": self.acceptance_report_reference,
            "artifact_integrity": self.artifact_integrity,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class ChampionPromotionResult:
    model_name: str
    model_version: str
    previous_champion: str | None
    status: str
    audit_tag: str
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "previous_champion": self.previous_champion,
            "status": self.status,
            "audit_tag": self.audit_tag,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class RollbackPlan:
    model_name: str
    target_version: str
    current_champion: str
    reason: str
    checks: tuple[str, ...]
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "target_version": self.target_version,
            "current_champion": self.current_champion,
            "reason": self.reason,
            "checks": list(self.checks),
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class RollbackResult:
    model_name: str
    from_version: str
    restored_version: str
    status: str
    audit_tag: str
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "from_version": self.from_version,
            "restored_version": self.restored_version,
            "status": self.status,
            "audit_tag": self.audit_tag,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class ChampionStatus:
    """Read-only view of the current champion and rollback readiness."""

    available: bool
    model_name: str | None = None
    champion_version: str | None = None
    promotion_timestamp: str | None = None
    acceptance_report_reference: str | None = None
    artifact_integrity: str = "UNKNOWN"
    previous_champion: str | None = None
    rollback_available: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "model_name": self.model_name,
            "champion_version": self.champion_version,
            "promotion_timestamp": self.promotion_timestamp,
            "acceptance_report_reference": self.acceptance_report_reference,
            "artifact_integrity": self.artifact_integrity,
            "previous_champion": self.previous_champion,
            "rollback_available": self.rollback_available,
        }


def _build_request(candidate: ChampionCandidate) -> promotion.PromotionRequest:
    return promotion.PromotionRequest(
        registered_model_name=candidate.registered_model_name,
        model_version=str(candidate.model_version),
        evaluation_run_id=candidate.evaluation_run_id,
        acceptance=candidate.evaluation,
        dataset_fingerprint=candidate.dataset_fingerprint,
        git_commit_sha=candidate.git_commit_sha,
        protocol_fingerprint=candidate.protocol_fingerprint,
        target_alias=candidate.target_alias,
    )


def acceptance_statuses(report_path: str) -> dict[str, str]:
    """Read candidate statuses from a Chapter 45 report without mutating it."""
    payload = json.loads(Path(report_path).read_text(encoding="utf-8"))
    reports = payload.get("reports", []) if isinstance(payload, Mapping) else []
    statuses: dict[str, str] = {}
    for report in reports:
        if isinstance(report, Mapping) and isinstance(report.get("candidate_id"), str):
            statuses[report["candidate_id"]] = str(report.get("status", "UNKNOWN"))
    return statuses


class ChampionPromotionService:
    """Promotion and rollback operations bound to one injected Registry client."""

    def __init__(
        self,
        client: Any,
        *,
        clock: Callable[[], str] = _utc_now,
    ) -> None:
        if client is None:
            raise ValueError("an explicit Registry client is required")
        self.client = client
        self.clock = clock

    def current_champion(self, model_name: str) -> str | None:
        return registry._get_alias_version(self.client, model_name, "champion")

    def status(self, model_name: str) -> ChampionStatus:
        """Return the current champion view; never read a filesystem path."""
        name = _require_text("model_name", model_name)
        champion = self.current_champion(name)
        if champion is None:
            return ChampionStatus(available=True, model_name=name)
        version = self.client.get_model_version(name, champion)
        tags = dict(getattr(version, "tags", {}) or {})
        audit_events = self._audit_events(name, champion, tags=tags)
        promotion_events = [event for event in audit_events if event.get("action") == "promotion"]
        rollback_events = [event for event in audit_events if event.get("action") == "rollback"]
        latest = promotion_events[-1] if promotion_events else {}
        return ChampionStatus(
            available=True,
            model_name=name,
            champion_version=champion,
            promotion_timestamp=latest.get("timestamp"),
            acceptance_report_reference=latest.get("acceptance_report_reference"),
            artifact_integrity=str(latest.get("artifact_integrity", "UNKNOWN")),
            previous_champion=latest.get("previous_version"),
            rollback_available=bool(promotion_events or rollback_events),
        )

    def plan(self, candidate: ChampionCandidate, *, verify_file: bool = False) -> PromotionPlan:
        """Validate an exact candidate and describe the alias change. No mutation."""
        if not isinstance(candidate, ChampionCandidate):
            raise TypeError("candidate must be ChampionCandidate")
        problems = candidate.validate(verify_file=verify_file)
        if problems:
            raise PromotionValidationError("; ".join(problems))
        request = _build_request(candidate)
        fingerprint = promotion.evaluation_fingerprint(request)
        previous = registry._get_alias_version(
            self.client, candidate.registered_model_name, candidate.target_alias
        )
        return PromotionPlan(
            candidate=candidate,
            request=request,
            previous_champion=previous,
            evaluation_fingerprint=fingerprint,
            proposed_alias_change={
                "alias": candidate.target_alias,
                "from": previous,
                "to": str(candidate.model_version),
            },
        )

    def promote(
        self,
        candidate: ChampionCandidate,
        authorization: PromotionAuthorization,
        *,
        plan: PromotionPlan | None = None,
        verify_file: bool = False,
    ) -> ChampionPromotionResult:
        """Promote one exact, accepted version after explicit authorization."""
        authorization.validate()
        plan = plan or self.plan(candidate, verify_file=verify_file)
        current = registry._get_alias_version(
            self.client, candidate.registered_model_name, candidate.target_alias
        )
        if current != plan.previous_champion:
            raise PromotionValidationError("champion alias changed during promotion")
        approval = promotion.HumanApproval(
            approver=authorization.approver,
            decision=promotion.ApprovalDecision.APPROVED,
            reason=authorization.reason,
            timestamp=self.clock(),
            registered_model_name=candidate.registered_model_name,
            model_version=str(candidate.model_version),
            evaluation_run_id=candidate.evaluation_run_id,
            acceptance_result=plan.request.acceptance.accepted,
            evaluation_fingerprint=plan.evaluation_fingerprint,
            target_alias=candidate.target_alias,
            previous_alias_version=plan.previous_champion,
        )
        timestamp = self.clock()
        audit = PromotionAuditReport(
            action="promotion",
            status="COMPLETED",
            model_name=candidate.registered_model_name,
            model_version=str(candidate.model_version),
            previous_version=plan.previous_champion,
            new_version=str(candidate.model_version),
            reason=authorization.reason,
            approver=authorization.approver,
            approval_reference=authorization.approval_reference,
            acceptance_report_reference=candidate.acceptance_report_reference,
            artifact_integrity="VERIFIED",
            timestamp=timestamp,
        )
        try:
            result = promotion.promote_approved_version(
                plan.request, approval, client=self.client
            )
        except Exception:
            failed = PromotionAuditReport(**(audit.to_dict() | {"status": "FAILED"}))
            try:
                self._write_audit(failed, "failed", AUDIT_TAG_PREFIX)
            except Exception:
                pass
            raise
        if (
            registry._get_alias_version(
                self.client, candidate.registered_model_name, candidate.target_alias
            )
            != str(candidate.model_version)
        ):
            raise PromotionValidationError("post-promotion alias verification failed")
        tag = self._write_audit(audit, "completed", AUDIT_TAG_PREFIX)
        return ChampionPromotionResult(
            model_name=candidate.registered_model_name,
            model_version=str(candidate.model_version),
            previous_champion=plan.previous_champion,
            status=result.status,
            audit_tag=tag,
            timestamp=timestamp,
        )

    def promote_from_acceptance_report(
        self,
        report_path: str,
        candidates: Mapping[str, ChampionCandidate],
        authorization: PromotionAuthorization,
    ) -> tuple[ChampionPromotionResult, ...]:
        """Promote only explicitly mapped ACCEPTED candidates from a report."""
        statuses = acceptance_statuses(report_path)
        accepted = sorted(name for name, status in statuses.items() if status == "ACCEPTED")
        if not accepted:
            raise NoEligibleCandidateError("no ACCEPTED candidate exists in the acceptance report")
        missing = [name for name in accepted if name not in candidates]
        if missing:
            raise PromotionValidationError(
                "no exact registered version is mapped for: " + ", ".join(missing)
            )
        return tuple(self.promote(candidates[name], authorization) for name in accepted)

    def plan_rollback(
        self,
        model_name: str,
        target_version: str,
        *,
        reason: str,
        artifact_verified: bool,
        compatibility_verified: bool,
    ) -> RollbackPlan:
        """Validate a rollback target without changing an alias."""
        name = _require_text("model_name", model_name)
        text_reason = _require_text("reason", reason)
        validate_safe_metadata("rollback_reason", text_reason)
        if not _VERSION_PATTERN.fullmatch(str(target_version)):
            raise PromotionValidationError("an explicit canonical target version is required")
        current = self.current_champion(name)
        if current is None:
            raise PromotionValidationError("there is no champion alias to roll back")
        if str(target_version) == current:
            raise PromotionValidationError("the rollback target is already the champion")
        if int(str(target_version)) >= int(current):
            raise PromotionValidationError("the rollback target must be an older version")
        try:
            target = self.client.get_model_version(name, str(target_version))
        except Exception:
            raise PromotionValidationError("the rollback target version does not exist") from None
        if str(getattr(target, "status", "")).upper() != "READY":
            raise PromotionValidationError("the rollback target version is not READY")
        if not registry._has_completed_champion_promotion(dict(getattr(target, "tags", {}) or {})):
            raise PromotionValidationError("the rollback target has no completed champion promotion")
        if not artifact_verified:
            raise PromotionValidationError("the rollback target artifact was not verified")
        if not compatibility_verified:
            raise PromotionValidationError("the rollback target compatibility was not verified")
        timestamp = self.clock()
        return RollbackPlan(
            model_name=name,
            target_version=str(target_version),
            current_champion=current,
            reason=text_reason,
            checks=(
                "target exists and is READY",
                "target has a completed champion promotion",
                "target artifact verified",
                "target compatibility verified",
                "no model version is deleted",
            ),
            timestamp=timestamp,
        )

    def rollback(
        self,
        plan: RollbackPlan,
        authorization: PromotionAuthorization,
    ) -> RollbackResult:
        """Restore a previously validated champion version after authorization."""
        authorization.validate()
        if not isinstance(plan, RollbackPlan):
            raise TypeError("plan must be RollbackPlan")
        current = self.current_champion(plan.model_name)
        if current != plan.current_champion:
            raise PromotionValidationError("champion alias changed during rollback")
        registry._apply_alias_transition(
            self.client, plan.model_name, plan.target_version, "champion"
        )
        if self.current_champion(plan.model_name) != plan.target_version:
            raise PromotionValidationError("post-rollback alias verification failed")
        timestamp = self.clock()
        audit = PromotionAuditReport(
            action="rollback",
            status="COMPLETED",
            model_name=plan.model_name,
            model_version=plan.target_version,
            previous_version=plan.current_champion,
            new_version=plan.target_version,
            reason=plan.reason,
            approver=authorization.approver,
            approval_reference=authorization.approval_reference,
            acceptance_report_reference=None,
            artifact_integrity="VERIFIED",
            timestamp=timestamp,
        )
        tag = self._write_audit(audit, "completed", AUDIT_TAG_PREFIX)
        return RollbackResult(
            model_name=plan.model_name,
            from_version=plan.current_champion,
            restored_version=plan.target_version,
            status="COMPLETED",
            audit_tag=tag,
            timestamp=timestamp,
        )

    def audit_history(self, model_name: str, model_version: str) -> tuple[dict[str, Any], ...]:
        """Return recorded audit events for one exact version, newest last."""
        name = _require_text("model_name", model_name)
        if not _VERSION_PATTERN.fullmatch(str(model_version)):
            raise PromotionValidationError("an explicit canonical version is required")
        try:
            version = self.client.get_model_version(name, str(model_version))
        except Exception:
            raise PromotionValidationError("the model version does not exist") from None
        return self._audit_events(name, str(model_version), tags=dict(getattr(version, "tags", {}) or {}))

    def _audit_events(
        self,
        model_name: str,
        model_version: str,
        *,
        tags: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], ...]:
        if tags is None:
            try:
                version = self.client.get_model_version(model_name, model_version)
            except Exception:
                return ()
            tags = dict(getattr(version, "tags", {}) or {})
        events: list[dict[str, Any]] = []
        for key, encoded in sorted(tags.items()):
            if not key.startswith(AUDIT_TAG_PREFIX):
                continue
            try:
                event = json.loads(encoded)
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(event, dict):
                events.append(event)
        return tuple(events)

    def _write_audit(
        self,
        audit: PromotionAuditReport,
        state: str,
        prefix: str,
    ) -> str:
        payload = audit.to_dict()
        validate_safe_metadata("champion_audit", payload)
        event_id = _event_id(payload)
        key = f"{prefix}{event_id}.{state}"
        self.client.set_model_version_tag(
            audit.model_name, audit.model_version, key,
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False),
        )
        return key
