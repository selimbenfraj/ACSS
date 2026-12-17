"""Read-only API integration checks for champion promotion status."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend.app.config import ACSSSettings
from backend.app.main import create_app
from mlops.mlflow import registry
from mlops.mlflow.champion_promotion import ChampionPromotionService


class _FakeStatusClient:
    def __init__(self) -> None:
        self.aliases = {"champion": "7"}
        self.version = SimpleNamespace(
            name="test-model",
            version="7",
            status="READY",
            tags={
                "acss.champion.audit.demo.completed": (
                    '{"action":"promotion","status":"COMPLETED",'
                    '"previous_version":"6","timestamp":"2026-12-16T12:00:00+00:00",'
                    '"acceptance_report_reference":"chapter45-acceptance-report",'
                    '"artifact_integrity":"VERIFIED"}'
                )
            },
        )

    def get_model_version(self, model_name, version):
        return self.version


def _settings() -> ACSSSettings:
    return ACSSSettings(
        environment="development",
        classifier_mode="development",
        model_name="test-model",
        model_version=None,
        model_alias=None,
    )


def test_status_endpoint_is_readable_and_exposes_no_paths(monkeypatch) -> None:
    client = _FakeStatusClient()
    monkeypatch.setattr(
        registry,
        "_get_alias_version",
        lambda _client, _name, alias: client.aliases.get(alias),
    )
    app = create_app(_settings())
    app.state.settings = _settings()
    app.state.champion_promotion_service = ChampionPromotionService(client)

    response = TestClient(app).get("/api/v1/promotion/status")

    assert response.status_code == 200
    payload = response.json()
    assert payload["available"] is True
    assert payload["champion_version"] == "7"
    assert payload["previous_champion"] == "6"
    assert payload["promotion_timestamp"] == "2026-12-16T12:00:00+00:00"
    assert payload["acceptance_report_reference"] == "chapter45-acceptance-report"
    assert payload["artifact_integrity"] == "VERIFIED"
    assert payload["rollback_available"] is True
    assert "\\" not in str(payload)
    assert "password" not in str(payload).casefold()


def test_status_endpoint_is_safe_when_no_service_is_injected() -> None:
    app = create_app(_settings())
    app.state.settings = _settings()

    response = TestClient(app).get("/api/v1/promotion/status")

    assert response.status_code == 200
    assert response.json() == {
        "available": False,
        "model_name": None,
        "champion_version": None,
        "promotion_timestamp": None,
        "acceptance_report_reference": None,
        "artifact_integrity": "UNKNOWN",
        "previous_champion": None,
        "rollback_available": False,
    }


def test_openapi_has_read_only_promotion_contract() -> None:
    schema = create_app(_settings()).openapi()

    assert "/api/v1/promotion/status" in schema["paths"]
    assert "get" in schema["paths"]["/api/v1/promotion/status"]
    assert "post" not in schema["paths"]["/api/v1/promotion/status"]
    assert "PromotionStatusResponse" in schema["components"]["schemas"]
