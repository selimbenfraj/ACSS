import pytest


@pytest.fixture(autouse=True)
def isolate_monitoring_storage(monkeypatch, tmp_path):
    """Keep API lifecycle tests away from any developer or MLflow database."""
    monkeypatch.setenv("ACSS_MONITORING_DB", str(tmp_path / "monitoring.sqlite3"))
