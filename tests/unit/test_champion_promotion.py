"""Isolated tests for controlled champion promotion and rollback.

Every test uses an in-memory fake Registry client. No real MLflow tracking
store, Registry, model version, alias, artifact, or volume is touched.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from mlops.evaluation.acceptance import (
    FinalEvaluationEvidence,
    evaluate_final_test_acceptance,
)
from mlops.mlflow import promotion, registry
from mlops.mlflow.champion_promotion import (
    ChampionCandidate,
    ChampionPromotionService,
    NoEligibleCandidateError,
    PromotionAuthorization,
    PromotionAuditReport,
    PromotionAuthorizationError,
    PromotionValidationError,
    acceptance_statuses,
)

MODEL_NAME = "test-champion-classifier"
RUN_ID = "synthetic-evaluation-run"
DATASET_FINGERPRINT = "sha256:" + "a" * 64
PROTOCOL_FINGERPRINT = "sha256:" + "b" * 64
COMMIT_SHA = "c" * 40
ARTIFACT_SHA = "d" * 64
METRICS = {
    "accuracy": 0.8,
    "precision_macro": 0.8,
    "recall_macro": 0.8,
    "f1_macro": 0.8,
    "f1_weighted": 0.8,
}
TIMESTAMP = "2026-12-16T12:00:00+00:00"


class FakeClient:
    """Minimal in-memory Registry surface used by the promotion service."""

    def __init__(self, *, champion: str | None = None, history_on_v1: bool = True) -> None:
        run_tags = {
            promotion.EVALUATION_SPLIT_TAG: "test",
            promotion.PROTOCOL_FROZEN_TAG: "true",
            promotion.EVALUATION_COUNT_TAG: "1",
            promotion.TEST_SELECTION_TAG: "false",
            promotion.TEST_CALIBRATION_TAG: "false",
            promotion.DATASET_FINGERPRINT_TAG: DATASET_FINGERPRINT,
            promotion.COMMIT_SHA_TAG: COMMIT_SHA,
            promotion.PROTOCOL_FINGERPRINT_TAG: PROTOCOL_FINGERPRINT,
            "acss.dataset.provenance": "approved-internal-experiment",
            "acss.dataset.version": "fixture-v1",
        }
        self.run = SimpleNamespace(
            info=SimpleNamespace(status="FINISHED"),
            data=SimpleNamespace(
                tags=run_tags,
                metrics={f"test_{name}": value for name, value in METRICS.items()},
            ),
        )
        common_tags = {
            registry.SOURCE_RUN_TAG: RUN_ID,
            promotion.DATASET_FINGERPRINT_TAG: DATASET_FINGERPRINT,
            promotion.COMMIT_SHA_TAG: COMMIT_SHA,
            promotion.PROTOCOL_FINGERPRINT_TAG: PROTOCOL_FINGERPRINT,
            "acss.dataset.provenance": "approved-internal-experiment",
            "acss.dataset.version": "fixture-v1",
            registry.VALIDATION_METRICS_TAG: json.dumps({"f1_macro": 0.8}),
        }
        self.versions = {
            "1": SimpleNamespace(
                name=MODEL_NAME,
                version="1",
                status="READY",
                run_id=RUN_ID,
                source="models:/synthetic-v1",
                tags={
                    **common_tags,
                    **(
                        {
                            promotion.HISTORY_TAG_PREFIX + "synthetic.completed": json.dumps(
                                {
                                    "action": "promotion",
                                    "alias": "champion",
                                    "status": "COMPLETED",
                                }
                            )
                        }
                        if history_on_v1
                        else {}
                    ),
                },
            ),
            "2": SimpleNamespace(
                name=MODEL_NAME,
                version="2",
                status="READY",
                run_id=RUN_ID,
                source="models:/synthetic-v2",
                tags=dict(common_tags),
            ),
        }
        self.aliases: dict[str, str] = {} if champion is None else {"champion": champion}
        self.audit_tags: list[str] = []

    def get_model_version(self, model_name, version):
        if model_name != MODEL_NAME or str(version) not in self.versions:
            raise LookupError("version missing")
        return self.versions[str(version)]

    def get_run(self, run_id):
        if run_id != RUN_ID:
            raise LookupError("run missing")
        return self.run

    def set_registered_model_alias(self, model_name, alias, version):
        self.aliases[alias] = str(version)

    def set_model_version_tag(self, model_name, version, key, value):
        self.versions[str(version)].tags[key] = value
        if key.startswith("acss.champion.audit."):
            self.audit_tags.append(key)

    def delete_model_version_tag(self, model_name, version, key):
        self.versions[str(version)].tags.pop(key, None)


@pytest.fixture
def registry_patch(monkeypatch):
    def _patch(client: FakeClient) -> FakeClient:
        monkeypatch.setattr(
            registry,
            "_get_alias_version",
            lambda _client, _name, alias: client.aliases.get(alias),
        )

        def apply(_client, _name, version, alias):
            client.aliases[alias] = str(version)

        monkeypatch.setattr(registry, "_apply_alias_transition", apply)
        return client

    return _patch


def _decision() -> object:
    evidence = FinalEvaluationEvidence(
        metrics=dict(METRICS),
        metric_minimums={"f1_macro": 0.7},
        dataset_provenance="approved-internal-experiment",
        dataset_version="fixture-v1",
        evaluation_split="test",
        protocol_frozen=True,
        evaluation_count=1,
        test_used_for_selection=False,
        test_used_for_calibration=False,
        dataset_fingerprint=DATASET_FINGERPRINT,
        code_commit_sha=COMMIT_SHA,
        protocol_fingerprint=PROTOCOL_FINGERPRINT,
    )
    return evaluate_final_test_acceptance(evidence)


def _candidate(**overrides: object) -> ChampionCandidate:
    values = {
        "registered_model_name": MODEL_NAME,
        "model_version": "2",
        "acceptance_report_reference": "chapter45-acceptance-report",
        "acceptance_status": "ACCEPTED",
        "evaluation": _decision(),
        "evaluation_run_id": RUN_ID,
        "dataset_fingerprint": DATASET_FINGERPRINT,
        "git_commit_sha": COMMIT_SHA,
        "protocol_fingerprint": PROTOCOL_FINGERPRINT,
        "expected_artifact_sha256": ARTIFACT_SHA,
        "observed_artifact_sha256": ARTIFACT_SHA,
        "signature_verified": True,
        "contract_compatible": True,
        "dependencies_compatible": True,
    }
    values.update(overrides)
    return ChampionCandidate(**values)


def _authorization(**overrides: object) -> PromotionAuthorization:
    values = {
        "approver": "reviewer-42",
        "reason": "reviewed frozen test evidence",
        "approval_reference": "approval-ticket-42",
        "confirm": True,
    }
    values.update(overrides)
    return PromotionAuthorization(**values)


def _service(client: FakeClient) -> ChampionPromotionService:
    return ChampionPromotionService(client, clock=lambda: TIMESTAMP)


def test_successful_promotion_in_isolated_registry(registry_patch) -> None:
    client = registry_patch(FakeClient())
    service = _service(client)

    result = service.promote(_candidate(), _authorization())

    assert result.status == "COMPLETED"
    assert result.model_version == "2"
    assert result.previous_champion is None
    assert client.aliases["champion"] == "2"
    assert any(key.endswith(".completed") for key in client.audit_tags)


def test_existing_champion_is_recorded_not_overwritten_silently(registry_patch) -> None:
    client = registry_patch(FakeClient(champion="1"))
    service = _service(client)

    plan = service.plan(_candidate())

    assert plan.previous_champion == "1"
    assert plan.proposed_alias_change == {"alias": "champion", "from": "1", "to": "2"}
    assert client.aliases["champion"] == "1"

    result = service.promote(_candidate(), _authorization())

    assert result.previous_champion == "1"
    assert client.aliases["champion"] == "2"


@pytest.mark.parametrize(
    "overrides",
    [
        {"acceptance_status": "BLOCKED"},
        {"acceptance_status": "REJECTED"},
        {"acceptance_status": "NEEDS_REVIEW"},
        {"expected_artifact_sha256": "e" * 64},
        {"observed_artifact_sha256": None},
        {"signature_verified": False},
        {"contract_compatible": False},
        {"dependencies_compatible": False},
        {"model_version": "latest"},
    ],
)
def test_ineligible_candidate_is_not_promoted(registry_patch, overrides) -> None:
    client = registry_patch(FakeClient(champion="1"))
    service = _service(client)

    with pytest.raises(PromotionValidationError):
        service.promote(_candidate(**overrides), _authorization())

    assert client.aliases["champion"] == "1"
    assert not client.audit_tags


def test_missing_acceptance_report_reference_blocks(registry_patch) -> None:
    client = registry_patch(FakeClient())
    service = _service(client)

    with pytest.raises(PromotionValidationError):
        service.promote(_candidate(acceptance_report_reference=""), _authorization())

    assert "champion" not in client.aliases


def test_missing_authorization_blocks(registry_patch) -> None:
    client = registry_patch(FakeClient())
    service = _service(client)

    with pytest.raises(PromotionAuthorizationError):
        service.promote(_candidate(), _authorization(confirm=False))

    assert "champion" not in client.aliases


def test_concurrent_alias_change_aborts_before_mutation(registry_patch) -> None:
    client = registry_patch(FakeClient(champion="1"))
    service = _service(client)
    candidate = _candidate()
    plan = service.plan(candidate)
    client.aliases["champion"] = "3"

    with pytest.raises(PromotionValidationError, match="changed during promotion"):
        service.promote(candidate, _authorization(), plan=plan)

    assert client.aliases["champion"] == "3"
    assert not client.audit_tags


def test_alias_update_failure_is_audited_without_changing_alias(registry_patch, monkeypatch) -> None:
    client = registry_patch(FakeClient(champion="1"))
    service = _service(client)

    def fail(*_args, **_kwargs):
        raise RuntimeError("alias update failed")

    monkeypatch.setattr(registry, "_apply_alias_transition", fail)
    with pytest.raises(RuntimeError, match="alias update failed"):
        service.promote(_candidate(), _authorization())

    assert client.aliases["champion"] == "1"
    assert any(key.endswith(".failed") for key in client.audit_tags)


def test_successful_rollback_restores_previous_champion(registry_patch) -> None:
    client = registry_patch(FakeClient(champion="1"))
    service = _service(client)
    service.promote(_candidate(), _authorization())

    plan = service.plan_rollback(
        MODEL_NAME,
        "1",
        reason="candidate regressed on aggregate monitoring",
        artifact_verified=True,
        compatibility_verified=True,
    )
    result = service.rollback(plan, _authorization(approval_reference="rollback-42"))

    assert result.status == "COMPLETED"
    assert client.aliases["champion"] == "1"
    assert any(
        key.startswith("acss.champion.audit.") and key.endswith(".completed")
        for key in client.audit_tags
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reason": ""},
        {"target_version": "2"},
        {"target_version": "3"},
        {"artifact_verified": False},
        {"compatibility_verified": False},
    ],
)
def test_failed_rollback_never_changes_alias(registry_patch, kwargs) -> None:
    client = registry_patch(FakeClient(champion="2"))
    service = _service(client)
    values = {
        "reason": "rollback reason",
        "target_version": "1",
        "artifact_verified": True,
        "compatibility_verified": True,
    }
    values.update(kwargs)

    with pytest.raises(PromotionValidationError):
        service.plan_rollback(MODEL_NAME, **values)

    assert client.aliases["champion"] == "2"


def test_rollback_target_without_history_is_rejected(registry_patch) -> None:
    client = registry_patch(FakeClient(champion="2", history_on_v1=False))
    service = _service(client)

    with pytest.raises(PromotionValidationError, match="completed champion promotion"):
        service.plan_rollback(
            MODEL_NAME,
            "1",
            reason="restore previous",
            artifact_verified=True,
            compatibility_verified=True,
        )

    assert client.aliases["champion"] == "2"


def test_audit_report_generation_and_status_view(registry_patch) -> None:
    client = registry_patch(FakeClient(champion="1"))
    service = _service(client)
    service.promote(_candidate(), _authorization())

    report = PromotionAuditReport(
        action="promotion",
        status="COMPLETED",
        model_name=MODEL_NAME,
        model_version="2",
        previous_version="1",
        new_version="2",
        reason="reviewed",
        approver="reviewer-42",
        approval_reference="ticket-42",
        acceptance_report_reference="chapter45-acceptance-report",
        artifact_integrity="VERIFIED",
        timestamp=TIMESTAMP,
    )
    payload = report.to_dict()
    assert payload["previous_version"] == "1"
    assert "/" not in payload["acceptance_report_reference"]

    status = service.status(MODEL_NAME)
    assert status.champion_version == "2"
    assert status.previous_champion == "1"
    assert status.artifact_integrity == "VERIFIED"
    assert status.rollback_available is True
    assert len(service.audit_history(MODEL_NAME, "2")) == 1


def test_no_promotion_when_no_candidate_is_accepted(registry_patch, tmp_path) -> None:
    client = registry_patch(FakeClient(champion="1"))
    service = _service(client)
    report = tmp_path / "acceptance.json"
    report.write_text(
        json.dumps(
            {
                "reports": [
                    {"candidate_id": "A", "status": "REJECTED"},
                    {"candidate_id": "B", "status": "BLOCKED"},
                    {"candidate_id": "C", "status": "NEEDS_REVIEW"},
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(NoEligibleCandidateError):
        service.promote_from_acceptance_report(
            str(report), {"A": _candidate()}, _authorization()
        )

    assert acceptance_statuses(str(report))["B"] == "BLOCKED"
    assert client.aliases["champion"] == "1"
    assert not client.audit_tags
