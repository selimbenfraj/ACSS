"""Read-only, bounded view of the explicitly configured local showcase server."""

from __future__ import annotations

import math
import os
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException
from mlflow import MlflowClient
from mlflow.entities import ViewType


router = APIRouter()
SHOWCASE_EXPERIMENTS = (
    "acss_ticket_classification",
    "acss_sentiment_analysis",
    "acss_rag_retrieval",
    "acss_llm_generation",
    "acss_anomaly_detection",
    "acss_incident_correlation",
    "acss_performance_targets",
)
SAFE_TAGS = {
    "record_type",
    "evaluation_type",
    "source_chapter",
    "source_report",
    "evaluation_scope",
    "dataset_provenance",
    "dataset_license",
    "redistribution",
    "model_family",
    "acceptance_status",
    "evaluation_status",
    "quality_status",
    "safety_status",
    "result_status",
    "interpretation",
    "measured",
    "production_approved",
    "acss.import.timestamp_semantics",
    "acss.import.duration_semantics",
}


def _configured_uri() -> str:
    if os.getenv("ACSS_DEMO_MODE", "").strip().casefold() != "true":
        raise HTTPException(status_code=404, detail="Not found")
    uri = os.getenv("ACSS_SHOWCASE_MLFLOW_URI", "").strip()
    parsed = urlsplit(uri)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise HTTPException(status_code=503, detail="Local MLflow is unavailable")
    return uri


@router.get("/showcase")
def mlflow_showcase_summary() -> dict[str, object]:
    """Return aggregate experiment/run metadata without artifact or input data."""
    uri = _configured_uri()
    try:
        client = MlflowClient(tracking_uri=uri)
        experiments: list[dict[str, object]] = []
        for name in SHOWCASE_EXPERIMENTS:
            experiment = client.get_experiment_by_name(name)
            if experiment is None:
                continue
            runs = client.search_runs(
                [experiment.experiment_id],
                run_view_type=ViewType.ACTIVE_ONLY,
                order_by=["attributes.start_time DESC"],
                max_results=25,
            )
            records: list[dict[str, object]] = []
            for run in runs:
                safe_metrics = {
                    key: float(value)
                    for key, value in run.data.metrics.items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
                }
                safe_tags = {
                    key: run.data.tags[key]
                    for key in SAFE_TAGS
                    if key in run.data.tags
                }
                records.append(
                    {
                        "run_id": run.info.run_id,
                        "name": run.data.tags.get("mlflow.runName", "Unnamed run"),
                        "status": run.info.status,
                        "metrics": safe_metrics,
                        "tags": safe_tags,
                        "started_at": run.info.start_time,
                    }
                )
            experiments.append(
                {
                    "experiment_id": experiment.experiment_id,
                    "name": experiment.name,
                    "runs": records,
                }
            )
        registry_models: list[dict[str, object]] = []
        registry_available = True
        try:
            for model in client.search_registered_models(max_results=50):
                registry_models.append(
                    {
                        "name": model.name,
                        "latest_versions": [
                            {"version": item.version, "status": item.status}
                            for item in (model.latest_versions or [])[:10]
                        ],
                        "aliases": dict(model.aliases or {}),
                    }
                )
        except Exception:
            registry_available = False
        return {
            "state": "available",
            "tracking_uri": uri,
            "ui_url": uri,
            "experiments": experiments,
            "registry_available": registry_available,
            "registered_models": registry_models,
            "read_only": True,
        }
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=503, detail="Local MLflow is unavailable") from None
