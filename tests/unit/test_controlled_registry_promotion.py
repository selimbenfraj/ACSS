from __future__ import annotations

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from mlops.evaluation.acceptance import (
    FinalEvaluationEvidence,
    evaluate_final_test_acceptance,
)
from mlops.mlflow import promotion, registry


METRICS = {
    "accuracy": 0.8,
    "precision_macro": 0.8,
    "recall_macro": 0.8,
    "f1_macro": 0.8,
    "f1_weighted": 0.8,
}
DATASET_FINGERPRINT = "sha256:" + "a" * 64
PROTOCOL_FINGERPRINT = "sha256:" + "b" * 64
COMMIT_SHA = "c" * 40
RUN_ID = "synthetic-evaluation-run"
MODEL_NAME = "test-classifier"


class FakeClient:
    def __init__(self, *, provenance="approved-internal-experiment", metrics=None):
        run_tags = {
            promotion.EVALUATION_SPLIT_TAG: "test",
            promotion.PROTOCOL_FROZEN_TAG: "true",
            promotion.EVALUATION_COUNT_TAG: "1",
            promotion.TEST_SELECTION_TAG: "false",
            promotion.TEST_CALIBRATION_TAG: "false",
            promotion.DATASET_FINGERPRINT_TAG: DATASET_FINGERPRINT,
            promotion.COMMIT_SHA_TAG: COMMIT_SHA,
            promotion.PROTOCOL_FINGERPRINT_TAG: PROTOCOL_FINGERPRINT,
            "acss.dataset.provenance": provenance,
            "acss.dataset.version": "fixture-v1",
        }
        self.run = SimpleNamespace(
            info=SimpleNamespace(status="FINISHED", experiment_id="test-experiment"),
            data=SimpleNamespace(
                tags=run_tags,
                metrics={
                    f"test_{name}": value
                    for name, value in (metrics or METRICS).items()
                },
            ),
        )
        self.version = SimpleNamespace(
            name=MODEL_NAME,
            version="2",
            status="READY",
            run_id=RUN_ID,
            source="models:/synthetic-logged-model",
            tags={
                registry.SOURCE_RUN_TAG: RUN_ID,
                promotion.DATASET_FINGERPRINT_TAG: DATASET_FINGERPRINT,
                promotion.COMMIT_SHA_TAG: COMMIT_SHA,
                promotion.PROTOCOL_FINGERPRINT_TAG: PROTOCOL_FINGERPRINT,
                "acss.dataset.provenance": provenance,
                "acss.dataset.version": "fixture-v1",
                registry.VALIDATION_METRICS_TAG: '{"f1_macro": 0.8}',
            },
        )
        self.aliases: dict[str, str] = {}
        self.version_reads = 0

    def get_model_version(self, model_name, version):
        if model_name != MODEL_NAME or version != "2":
            raise LookupError("version missing")
        self.version_reads += 1
        return self.version

    def get_run(self, run_id):
        if run_id != RUN_ID:
            raise LookupError("run missing")
        return self.run

    def set_registered_model_alias(self, model_name, alias, version):
        self.aliases[alias] = str(version)

    def set_model_version_tag(self, model_name, version, key, value):
        self.version.tags[key] = value

    def delete_model_version_tag(self, model_name, version, key):
        self.version.tags.pop(key, None)


def _request(client: FakeClient, *, metrics=None, minimums=None, alias="candidate"):
    evidence = FinalEvaluationEvidence(
        metrics=metrics or METRICS,
        metric_minimums=minimums or {"f1_macro": 0.7},
        dataset_provenance=client.run.data.tags["acss.dataset.provenance"],
        dataset_version="fixture-v1",
        evaluation_split=client.run.data.tags[promotion.EVALUATION_SPLIT_TAG],
        protocol_frozen=client.run.data.tags[promotion.PROTOCOL_FROZEN_TAG] == "true",
        evaluation_count=int(client.run.data.tags[promotion.EVALUATION_COUNT_TAG]),
        test_used_for_selection=client.run.data.tags[promotion.TEST_SELECTION_TAG] == "true",
        test_used_for_calibration=client.run.data.tags[promotion.TEST_CALIBRATION_TAG] == "true",
        dataset_fingerprint=DATASET_FINGERPRINT,
        code_commit_sha=COMMIT_SHA,
        protocol_fingerprint=PROTOCOL_FINGERPRINT,
    )
    decision = evaluate_final_test_acceptance(evidence)
    return promotion.PromotionRequest(
        registered_model_name=MODEL_NAME,
        model_version="2",
        evaluation_run_id=RUN_ID,
        acceptance=decision,
        dataset_fingerprint=DATASET_FINGERPRINT,
        git_commit_sha=COMMIT_SHA,
        protocol_fingerprint=PROTOCOL_FINGERPRINT,
        target_alias=alias,
    )


def _approval(request, *, decision=promotion.ApprovalDecision.APPROVED, **overrides):
    value = {
        "approver": "reviewer-42",
        "decision": decision,
        "reason": "reviewed frozen test evidence",
        "timestamp": "2026-12-15T12:00:00+00:00",
        "registered_model_name": request.registered_model_name,
        "model_version": request.model_version,
        "evaluation_run_id": request.evaluation_run_id,
        "acceptance_result": request.acceptance.accepted,
        "evaluation_fingerprint": promotion.evaluation_fingerprint(request),
        "target_alias": request.target_alias,
        "previous_alias_version": None,
    }
    value.update(overrides)
    return promotion.HumanApproval(**value)


def _patch_registry(monkeypatch, client):
    monkeypatch.setattr(registry, "_get_alias_version", lambda _c, _n, alias: client.aliases.get(alias))

    def apply(_client, name, version, alias):
        client.aliases[alias] = str(version)

    monkeypatch.setattr(registry, "_apply_alias_transition", apply)


def test_approval_and_candidate_promotion_are_bound_and_recorded(monkeypatch):
    client = FakeClient()
    _patch_registry(monkeypatch, client)
    request = _request(client)
    approval = _approval(request)

    result = promotion.promote_approved_version(request, approval, client=client)

    assert result.status == "COMPLETED"
    assert client.aliases == {"candidate": "2"}
    tags = client.version.tags
    assert any(key.startswith(promotion.APPROVAL_TAG_PREFIX) for key in tags)
    assert any(key.endswith(".prepared") for key in tags if key.startswith(promotion.HISTORY_TAG_PREFIX))
    completed = [
        value for key, value in tags.items()
        if key.startswith(promotion.HISTORY_TAG_PREFIX) and key.endswith(".completed")
    ]
    assert len(completed) == 1
    assert '"evaluation_run_id":"synthetic-evaluation-run"' in completed[0]


def test_serving_verification_requires_approved_active_champion_history(monkeypatch):
    client = FakeClient(provenance="approved-internal-experiment")
    _patch_registry(monkeypatch, client)
    request = _request(client, alias="champion")
    approval = _approval(request)
    promotion.promote_approved_version(request, approval, client=client)

    promotion.verify_promoted_champion_for_serving(
        client, MODEL_NAME, "2", registered_version=client.version
    )

    approval_key = next(
        key for key in client.version.tags if key.startswith(promotion.APPROVAL_TAG_PREFIX)
    )
    payload = json.loads(client.version.tags[approval_key])
    payload["decision"] = "REJECTED"
    client.version.tags[approval_key] = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    with pytest.raises(ValueError, match="No valid Chapter 35"):
        promotion.verify_promoted_champion_for_serving(
            client, MODEL_NAME, "2", registered_version=client.version
        )


def test_serving_verification_rejects_non_champion_or_synthetic(monkeypatch):
    candidate_client = FakeClient(provenance="approved-internal-experiment")
    _patch_registry(monkeypatch, candidate_client)
    candidate_request = _request(candidate_client, alias="candidate")
    promotion.promote_approved_version(
        candidate_request, _approval(candidate_request), client=candidate_client
    )
    with pytest.raises(ValueError, match="currently promoted champion"):
        promotion.verify_promoted_champion_for_serving(
            candidate_client, MODEL_NAME, "2", registered_version=candidate_client.version
        )

    synthetic_client = FakeClient(provenance="synthetic")
    _patch_registry(monkeypatch, synthetic_client)
    with pytest.raises(ValueError, match="Synthetic"):
        promotion.verify_promoted_champion_for_serving(
            synthetic_client, MODEL_NAME, "2", registered_version=synthetic_client.version
        )


def test_rejected_human_decision_is_recorded_without_alias_change(monkeypatch):
    client = FakeClient()
    _patch_registry(monkeypatch, client)
    request = _request(client)
    approval = _approval(request, decision=promotion.ApprovalDecision.REJECTED)

    with pytest.raises(PermissionError, match="rejected"):
        promotion.promote_approved_version(request, approval, client=client)

    assert client.aliases == {}
    assert any(key.startswith(promotion.APPROVAL_TAG_PREFIX) for key in client.version.tags)


@pytest.mark.parametrize(
    ("tag", "value", "message"),
    [
        (promotion.EVALUATION_SPLIT_TAG, "validation", "metadata"),
        (promotion.PROTOCOL_FROZEN_TAG, "false", "metadata"),
        (promotion.EVALUATION_COUNT_TAG, "2", "metadata"),
        (promotion.TEST_SELECTION_TAG, "true", "metadata"),
        (promotion.TEST_CALIBRATION_TAG, "true", "metadata"),
        (promotion.DATASET_FINGERPRINT_TAG, "", "metadata"),
        (promotion.COMMIT_SHA_TAG, "", "metadata"),
        (promotion.PROTOCOL_FINGERPRINT_TAG, "", "metadata"),
    ],
)
def test_evaluation_tag_mismatch_blocks_promotion(monkeypatch, tag, value, message):
    client = FakeClient()
    _patch_registry(monkeypatch, client)
    request = _request(client)
    # Keep the submitted acceptance decision valid, then corrupt only the
    # persisted run metadata to exercise the registry consistency check.
    client.run.data.tags[tag] = value

    with pytest.raises(ValueError, match=message):
        promotion.promote_approved_version(request, _approval(request), client=client)

    assert client.aliases == {}


def test_missing_registry_version_and_missing_evaluation_run_are_rejected(monkeypatch):
    client = FakeClient()
    request = _request(client)
    _patch_registry(monkeypatch, client)
    client.get_model_version = lambda *_args: (_ for _ in ()).throw(LookupError())
    with pytest.raises(ValueError, match="version does not exist"):
        promotion.promote_approved_version(request, _approval(request), client=client)

    client = FakeClient()
    request = _request(client)
    _patch_registry(monkeypatch, client)
    client.get_run = lambda *_args: (_ for _ in ()).throw(LookupError())
    with pytest.raises(ValueError, match="run does not exist"):
        promotion.promote_approved_version(request, _approval(request), client=client)


def test_wrong_source_run_and_non_ready_version_are_rejected(monkeypatch):
    client = FakeClient()
    client.version.run_id = "another-run"
    _patch_registry(monkeypatch, client)
    request = _request(client)
    with pytest.raises(ValueError, match="exact model version"):
        promotion.promote_approved_version(request, _approval(request), client=client)

    client = FakeClient()
    client.version.status = "PENDING_REGISTRATION"
    _patch_registry(monkeypatch, client)
    request = _request(client)
    with pytest.raises(ValueError, match="not READY"):
        promotion.promote_approved_version(request, _approval(request), client=client)


def test_failed_acceptance_or_missing_thresholds_cannot_promote(monkeypatch):
    client = FakeClient()
    _patch_registry(monkeypatch, client)
    low_metrics = dict(METRICS, f1_macro=0.4)
    client.run.data.metrics["test_f1_macro"] = 0.4
    request = _request(client, metrics=low_metrics)
    with pytest.raises(ValueError, match="Acceptance Gate did not pass"):
        promotion.promote_approved_version(request, _approval(request), client=client)

    invalid = _request(client)
    invalid_decision = deepcopy(invalid.acceptance)
    object.__setattr__(invalid_decision, "metric_minimums", {})
    invalid = promotion.PromotionRequest(**(invalid.__dict__ | {"acceptance": invalid_decision}))
    with pytest.raises(ValueError):
        promotion.promote_approved_version(invalid, _approval(invalid), client=client)


def test_non_finite_run_metric_fails_closed(monkeypatch):
    client = FakeClient()
    client.run.data.metrics["test_f1_macro"] = float("nan")
    _patch_registry(monkeypatch, client)
    request = _request(client)
    with pytest.raises(ValueError):
        promotion.promote_approved_version(request, _approval(request), client=client)


@pytest.mark.parametrize(
    "approval_overrides",
    [
        {"registered_model_name": "another-model"},
        {"model_version": "1"},
        {"evaluation_run_id": "another-run"},
        {"evaluation_fingerprint": "0" * 64},
        {"acceptance_result": False},
        {"timestamp": "2026-12-15T12:00:00"},
        {"approver": ""},
        {"reason": ""},
    ],
)
def test_mismatched_or_invalid_approval_is_rejected(monkeypatch, approval_overrides):
    client = FakeClient()
    _patch_registry(monkeypatch, client)
    request = _request(client)
    approval = _approval(request, **approval_overrides)
    with pytest.raises((ValueError, TypeError)):
        promotion.promote_approved_version(request, approval, client=client)
    assert client.aliases == {}


def test_approval_for_different_run_is_rejected(monkeypatch):
    client = FakeClient()
    _patch_registry(monkeypatch, client)
    request = _request(client)
    with pytest.raises(ValueError, match="evaluation_run_id"):
        promotion.promote_approved_version(
            request,
            _approval(request, evaluation_run_id="different-run"),
            client=client,
        )


def test_changed_version_between_validation_and_transition_is_rejected(monkeypatch):
    client = FakeClient()
    _patch_registry(monkeypatch, client)
    request = _request(client)
    approval = _approval(request)
    original_get = client.get_model_version
    reads = 0

    def changed_on_final_read(name, version):
        nonlocal reads
        reads += 1
        value = original_get(name, version)
        if reads >= 3:
            value = deepcopy(value)
            value.source = "models:/changed-artifact"
            return value
        return value

    client.get_model_version = changed_on_final_read
    with pytest.raises(ValueError, match="version changed"):
        promotion.promote_approved_version(request, approval, client=client)
    assert client.aliases == {}


def test_changed_existing_alias_requires_new_approval(monkeypatch):
    client = FakeClient()
    client.aliases["candidate"] = "1"
    _patch_registry(monkeypatch, client)
    request = _request(client)
    approval = _approval(request, previous_alias_version=None)
    with pytest.raises(ValueError, match="previous_alias_version"):
        promotion.promote_approved_version(request, approval, client=client)
    assert client.aliases == {"candidate": "1"}


def test_partial_alias_failure_is_reported_and_history_records_unknown_state(monkeypatch):
    client = FakeClient()

    def partially_apply(_client, name, version, alias):
        client.aliases[alias] = str(version)
        raise RuntimeError("simulated alias/tag partial failure")

    monkeypatch.setattr(registry, "_get_alias_version", lambda _c, _n, alias: client.aliases.get(alias))
    monkeypatch.setattr(registry, "_apply_alias_transition", partially_apply)
    request = _request(client)

    with pytest.raises(RuntimeError, match="partial failure"):
        promotion.promote_approved_version(request, _approval(request), client=client)

    assert client.aliases == {"candidate": "2"}
    failed = [
        value for key, value in client.version.tags.items()
        if key.startswith(promotion.HISTORY_TAG_PREFIX) and key.endswith(".failed")
    ]
    assert len(failed) == 1
    assert '"status":"FAILED_PARTIAL_OR_UNKNOWN"' in failed[0]


def test_synthetic_provenance_cannot_become_champion(monkeypatch):
    client = FakeClient(provenance="synthetic")
    _patch_registry(monkeypatch, client)
    request = _request(client, alias="champion")
    approval = _approval(request)
    with pytest.raises(ValueError, match="Synthetic evaluations"):
        promotion.promote_approved_version(request, approval, client=client)
    assert client.aliases == {}


def test_rollback_requires_previously_promoted_champion_history(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(registry, "configure_tracking", lambda: None)
    monkeypatch.setattr(registry, "MlflowClient", lambda: client)
    monkeypatch.setattr(registry, "_require_ready_version", lambda *_args: client.version)
    monkeypatch.setattr(registry, "_get_alias_version", lambda _c, _n, alias: client.aliases.get(alias))
    monkeypatch.setattr(registry, "_sync_lifecycle_tags", lambda *_args: None)
    client.aliases["champion"] = "3"
    client.version.version = "2"
    with pytest.raises(ValueError, match="no recorded successful champion promotion"):
        registry.rollback_champion(MODEL_NAME, 2, reason="rollback test")

    client.version.tags["acss.promotion.history.prior.completed"] = (
        '{"action":"promotion","alias":"champion","status":"COMPLETED"}'
    )
    client.aliases["champion"] = "3"
    registry.rollback_champion(MODEL_NAME, 2, reason="rollback test")
    assert client.aliases["champion"] == "2"
    assert any("history.rollback." in key for key in client.version.tags)
