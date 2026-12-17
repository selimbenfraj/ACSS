from __future__ import annotations

import pytest
import sqlite3
from pathlib import Path

from scripts.evaluate_rag_synthetic import log_to_explicit_local_store, run_benchmark


def test_synthetic_retrieval_benchmark_is_50_cases_and_aggregate_only():
    result = run_benchmark()
    assert result["query_count"] == 50
    assert result["document_count"] == 50
    assert result["dataset_provenance"] == "synthetic"
    assert set(result["metrics"]) == {"retrieval_recall_at_3", "mrr", "ndcg_at_3"}
    assert all(value == 1.0 for value in result["metrics"].values())
    assert "cases" not in result and "documents" not in result


@pytest.mark.parametrize("uri", ["https://example.invalid/mlflow", "sqlite:///:memory:"])
def test_optional_tracking_rejects_remote_or_nonpersistent_targets(uri):
    with pytest.raises(ValueError, match="existing local SQLite"):
        log_to_explicit_local_store(run_benchmark(), uri)


def test_optional_tracking_logs_only_aggregates_to_isolated_sqlite(tmp_path, monkeypatch):
    database = tmp_path / "isolated-rag-mlflow.db"
    with sqlite3.connect(database):
        pass
    monkeypatch.setenv("MLFLOW_EXPERIMENT_RAG", "acss-rag-drafting")
    uri = f"sqlite:///{database.resolve().as_posix()}"
    result = run_benchmark()
    run_id = log_to_explicit_local_store(result, uri)

    import mlflow
    from mlflow.tracking import MlflowClient

    original_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    try:
        client = MlflowClient()
        run = client.get_run(run_id)
        assert run.data.tags["acss.dataset.provenance"] == "synthetic"
        assert run.data.metrics["mrr"] == 1.0
        artifacts = client.list_artifacts(run_id)
        assert [item.path for item in artifacts] == ["evaluation"]
        downloaded = Path(client.download_artifacts(run_id, "evaluation/aggregate_metrics.json"))
        assert downloaded.exists()
        content = downloaded.read_text(encoding="utf-8")
        assert "cases" not in content and "synthetic-vpn" not in content
    finally:
        mlflow.set_tracking_uri(original_uri)
