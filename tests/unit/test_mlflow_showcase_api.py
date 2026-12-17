from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from backend.app.api.v1 import mlflow_showcase


class FakeClient:
    def __init__(self, tracking_uri: str) -> None:
        assert tracking_uri == "http://127.0.0.1:5000"

    def get_experiment_by_name(self, name: str):
        return SimpleNamespace(experiment_id="7", name=name) if name == "acss_ticket_classification" else None

    def search_runs(self, experiment_ids, **kwargs):
        assert experiment_ids == ["7"]
        assert kwargs["max_results"] == 25
        return [SimpleNamespace(info=SimpleNamespace(run_id="run-1", status="FINISHED", start_time=123), data=SimpleNamespace(metrics={"f1_macro": 0.63, "invalid": float("nan")}, tags={"mlflow.runName": "historical import", "source_chapter": "28", "customer_email": "must not escape"}))]

    def search_registered_models(self, max_results: int):
        assert max_results == 50
        return []


def test_showcase_returns_bounded_safe_metadata(monkeypatch):
    monkeypatch.setenv("ACSS_DEMO_MODE", "true")
    monkeypatch.setenv("ACSS_SHOWCASE_MLFLOW_URI", "http://127.0.0.1:5000")
    monkeypatch.setattr(mlflow_showcase, "MlflowClient", FakeClient)
    result = mlflow_showcase.mlflow_showcase_summary()
    assert result["state"] == "available"
    assert result["read_only"] is True
    assert result["registered_models"] == []
    run = result["experiments"][0]["runs"][0]
    assert run["metrics"] == {"f1_macro": 0.63}
    assert run["tags"] == {"source_chapter": "28"}
    assert "customer_email" not in str(result)


def test_showcase_route_is_disabled_outside_demo_mode(monkeypatch):
    monkeypatch.delenv("ACSS_DEMO_MODE", raising=False)
    monkeypatch.setenv("ACSS_SHOWCASE_MLFLOW_URI", "http://127.0.0.1:5000")
    with pytest.raises(HTTPException) as exc:
        mlflow_showcase.mlflow_showcase_summary()
    assert exc.value.status_code == 404


@pytest.mark.parametrize("uri", ["https://dagshub.com/remote", "http://example.com:5000", "http://user:secret@127.0.0.1:5000", "http://127.0.0.1:5000/path"])
def test_showcase_rejects_remote_or_credentialed_uris(monkeypatch, uri):
    monkeypatch.setenv("ACSS_DEMO_MODE", "true")
    monkeypatch.setenv("ACSS_SHOWCASE_MLFLOW_URI", uri)
    with pytest.raises(HTTPException) as exc:
        mlflow_showcase.mlflow_showcase_summary()
    assert exc.value.status_code == 503
    assert exc.value.detail == "Local MLflow is unavailable"
