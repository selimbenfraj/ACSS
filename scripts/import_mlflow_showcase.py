"""Idempotently import verified ACSS evaluation evidence into a local showcase.

This script imports aggregate metrics and public code/documentation metadata only.
It never loads datasets, model artifacts, checkpoints, or historical MLflow stores.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from mlflow import MlflowClient
from mlflow.entities import ViewType


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class EvidenceRun:
    key: str
    experiment: str
    name: str
    chapter: str
    source: str
    scope: str
    provenance: str
    metrics: dict[str, float] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)


HISTORICAL_RUNS = (
    EvidenceRun(
        key="historical:chapter28:linearsvc:test:v1",
        experiment="acss_ticket_classification",
        name="Chapter 28 · LinearSVC · historical test",
        chapter="28",
        source="docs/mlops/chapter45_model_acceptance.md",
        scope="held-out test; historical report; not recomputed",
        provenance="kaggle-v8-approved-internal-academic",
        metrics={"accuracy": 0.653333, "f1_macro": 0.632406},
        params={"estimator": "LinearSVC", "features": "word TF-IDF + character TF-IDF"},
        tags={"model_family": "LinearSVC", "acceptance_status": "historical; not production approved"},
    ),
    EvidenceRun(
        key="historical:chapter33:calibrated-linearsvc:test:v1",
        experiment="acss_ticket_classification",
        name="Chapter 33 · calibrated LinearSVC · historical test",
        chapter="33",
        source="docs/chapter33_calibrated_classifier.md",
        scope="one frozen held-out test evaluation; historical report; not recomputed",
        provenance="kaggle-v8-approved-internal-academic",
        metrics={
            "accuracy": 0.663333,
            "precision_macro": 0.660644,
            "recall_macro": 0.634017,
            "f1_macro": 0.637601,
            "f1_weighted": 0.647263,
        },
        params={
            "estimator": "CalibratedClassifierCV(LinearSVC)",
            "calibration_method": "sigmoid",
            "calibration_ensemble": False,
            "preprocessing": "PII anonymizer + word/character TF-IDF",
        },
        tags={"model_family": "Calibrated LinearSVC", "acceptance_status": "historical; not production approved"},
    ),
    EvidenceRun(
        key="historical:chapter29:xlmr:validation:v1",
        experiment="acss_ticket_classification",
        name="Chapter 29 · XLM-R · validation only",
        chapter="29",
        source="docs/chapter29_execution_record.md",
        scope="validation only; no verified held-out test result; checkpoint lost",
        provenance="kaggle-v8-approved-internal-academic",
        metrics={"f1_macro": 0.6549915, "accuracy": 0.6616667},
        params={"estimator": "XLM-RoBERTa", "completed_epochs": 5, "checkpoint_status": "lost with Colab runtime"},
        tags={"model_family": "XLM-RoBERTa", "acceptance_status": "not validated for deployment", "test_metrics": "unavailable"},
    ),
    EvidenceRun(
        key="historical:chapter49:vader:runtime-evidence:v1",
        experiment="acss_sentiment_analysis",
        name="VADER · runtime inventory · no labeled evaluation",
        chapter="49",
        source="docs/chapters/chapter49_dual_lane_auto_triage.md",
        scope="synthetic functional fixtures; no labeled accuracy evaluation",
        provenance="synthetic-functional-fixtures",
        params={"model": "VADER", "library_version": "3.3.2", "language_support": "English only", "score_semantics": "compound sentiment score; not a probability"},
        tags={"evaluation_status": "functional only; statistical quality not measured"},
    ),
    EvidenceRun(
        key="historical:chapter50:bm25:heldout-v1",
        experiment="acss_rag_retrieval",
        name="Chapter 50 · BM25 · held-out synthetic retrieval",
        chapter="50",
        source="docs/chapter50_rag_llm_system.md",
        scope="8-query held-out synthetic comparison; separate from 50-query smoke test",
        provenance="synthetic",
        metrics={"precision_at_1": 0.80, "recall_at_3": 0.70, "mrr": 0.90, "ndcg_at_3": 0.7066},
        params={"retriever": "BM25", "query_count": 8, "embedding_revision": "not applicable"},
        tags={"model_family": "BM25", "cross_lane_leakage": "0 observed"},
    ),
    EvidenceRun(
        key="historical:chapter50:e5:heldout-v1",
        experiment="acss_rag_retrieval",
        name="Chapter 50 · multilingual E5 · held-out synthetic retrieval",
        chapter="50",
        source="docs/chapter50_rag_llm_system.md",
        scope="8-query held-out synthetic comparison; separate from 50-query smoke test",
        provenance="synthetic",
        metrics={"precision_at_1": 1.00, "recall_at_3": 0.80, "mrr": 1.00, "ndcg_at_3": 0.8453},
        params={"retriever": "dense multilingual E5 Small", "query_count": 8, "embedding_revision": "4a4cddf9cf6d77a61cc1c73f824ec2127773db85", "embedding_dimensions": 384},
        tags={"model_family": "multilingual-E5-small", "cross_lane_leakage": "0 observed"},
    ),
    EvidenceRun(
        key="historical:chapter50:hybrid-rrf:heldout-v1",
        experiment="acss_rag_retrieval",
        name="Chapter 50 · Hybrid RRF · held-out synthetic retrieval",
        chapter="50",
        source="docs/chapter50_rag_llm_system.md",
        scope="8-query held-out synthetic comparison; separate from 50-query smoke test",
        provenance="synthetic",
        metrics={"precision_at_1": 0.80, "recall_at_3": 0.90, "mrr": 0.90, "ndcg_at_3": 0.8613},
        params={"retriever": "Hybrid RRF", "query_count": 8, "embedding_revision": "4a4cddf9cf6d77a61cc1c73f824ec2127773db85"},
        tags={"model_family": "BM25 + dense E5 + reciprocal rank fusion", "cross_lane_leakage": "0 observed"},
    ),
    EvidenceRun(
        key="historical:chapter50:bm25:smoke-50:v1",
        experiment="acss_rag_retrieval",
        name="Chapter 50 · BM25 · 50-query synthetic smoke",
        chapter="50",
        source="docs/chapter50_rag_llm_system.md",
        scope="50-query synthetic smoke test; not comparable to the held-out 8-query set",
        provenance="synthetic",
        metrics={"precision_at_1": 1.0, "recall_at_3": 1.0, "mrr": 1.0, "ndcg_at_3": 1.0},
        params={"retriever": "BM25", "query_count": 50, "evaluation_kind": "smoke test"},
        tags={"model_family": "BM25", "interpretation": "fixture-aligned smoke result; not a quality claim"},
    ),
    EvidenceRun(
        key="historical:chapter50:mistral:generation:v1",
        experiment="acss_llm_generation",
        name="Chapter 50 · Mistral 7B Q4_K_M · synthetic runtime evidence",
        chapter="50",
        source="docs/chapter50_rag_llm_system.md",
        scope="synthetic runtime observations; four cited-response scenarios and one compound injection case",
        provenance="synthetic",
        metrics={"expected_fact_coverage": 8 / 9, "cited_response_scenarios": 4, "injection_cases": 1},
        params={"model": "Mistral 7B Q4_K_M", "latency_lower_seconds": 68.57, "latency_upper_seconds": 125.82, "prompt_version": "not recorded in source summary"},
        tags={"quality_status": "small runtime sample; not a statistical estimate", "safety_status": "one injection case; no robustness claim"},
    ),
    *(
        EvidenceRun(
            key=f"historical:chapter51:anomaly:{slug}:v1",
            experiment="acss_anomaly_detection",
            name=f"Chapter 51 · {label} · synthetic evaluation",
            chapter="51",
            source="docs/chapter51_anomaly_incident_intelligence.md",
            scope="synthetic detector evaluation; 280 training windows and 120 evaluation windows",
            provenance="synthetic",
            metrics={"precision": precision, "recall": recall, "f1": f1, "false_positives": float(fp)},
            params={"detector": label, "training_windows": 280, "evaluation_windows": 120},
            tags={"model_family": label, "acceptance_status": "synthetic only; not production approved"},
        )
        for slug, label, precision, recall, f1, fp in (
            ("rolling-zscore", "Rolling Z-Score", 1.0, 0.267, 0.421, 0),
            ("mad", "MAD", 1.0, 0.367, 0.537, 0),
            ("ewma", "EWMA", 0.957, 0.733, 0.830, 1),
            ("isolation-forest", "Isolation Forest", 0.938, 1.0, 0.968, 2),
        )
    ),
    EvidenceRun(
        key="historical:chapter51:anomaly:combined-v2:v1",
        experiment="acss_anomaly_detection",
        name="Chapter 51 · combined IF and EWMA · held-out synthetic v2",
        chapter="51",
        source="docs/chapter51_anomaly_incident_intelligence.md",
        scope="chronological synthetic v2 held-out benchmark; 5 incidents detected out of 6",
        provenance="synthetic",
        metrics={"precision": 0.7748, "recall": 0.7107, "f1": 0.7414, "incidents_detected": 5.0, "incidents_expected": 6.0},
        params={"detector": "COMBINED_IF_AND_EWMA", "benchmark_fingerprint": "804f57afa25290796fc216b614f6d6098888aa45d2b8350ea49a34ddbd880fb5"},
        tags={"interpretation": "distinct from individual detector benchmark", "acceptance_status": "synthetic only"},
    ),
    EvidenceRun(
        key="historical:chapter51:correlation:four-example:v1",
        experiment="acss_incident_correlation",
        name="Chapter 51 · E5 + DBSCAN · four-example correlation benchmark",
        chapter="51",
        source="docs/chapter51_anomaly_incident_intelligence.md",
        scope="four synthetic examples; DBSCAN merged all four; grouping remains disabled",
        provenance="synthetic",
        metrics={"pairwise_precision": 0.333, "pairwise_recall": 1.0, "pairwise_f1": 0.5},
        params={"embedding": "multilingual E5", "similarity": "cosine", "clustering": "DBSCAN", "example_count": 4},
        tags={"result_status": "unsuccessful grouping; not production approved"},
    ),
    EvidenceRun(
        key="historical:chapter51:correlation:corr03:v1",
        experiment="acss_incident_correlation",
        name="Chapter 51 · CORR-03 · correlation reproduction",
        chapter="51",
        source="docs/operations/chapter51-validation/validation_record.md",
        scope="synthetic reproduction; false merge behavior documented; automatic grouping disabled",
        provenance="synthetic",
        metrics={"precision": 0.316, "recall": 1.0, "f1": 0.480, "incorrect_merges": 65.0},
        params={"scenario": "CORR-03", "ticket_count": 36},
        tags={"result_status": "known false-merge behavior; not production approved"},
    ),
)

TARGETS = (
    ("LinearSVC", 0.632406, 0.842, "historical held-out test"),
    ("Calibrated LinearSVC", 0.637601, 0.896, "historical held-out test"),
    ("XLM-R", 0.6549915, 0.934, "historical validation only; not test"),
    ("Rolling Z-Score", 0.421, 0.823, "historical synthetic evaluation"),
    ("MAD", 0.537, 0.875, "historical synthetic evaluation"),
    ("EWMA", 0.830, 0.928, "historical synthetic evaluation"),
    ("Isolation Forest", 0.968, 0.968, "historical synthetic evaluation"),
    ("E5 Correlation", 0.500, 0.912, "historical four-example synthetic benchmark"),
)

EXPERIMENTS = (
    "acss_ticket_classification",
    "acss_sentiment_analysis",
    "acss_rag_retrieval",
    "acss_llm_generation",
    "acss_anomaly_detection",
    "acss_incident_correlation",
    "acss_performance_targets",
)


def _code_provenance() -> dict[str, str]:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=REPOSITORY_ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"code_revision": revision, "code_worktree_state": "modified" if dirty else "clean"}
    except (OSError, subprocess.CalledProcessError):
        return {"code_revision": "unavailable", "code_worktree_state": "unavailable"}


def _plot(metrics: dict[str, float], title: str, destination: Path) -> None:
    names = list(metrics)
    values = [metrics[name] for name in names]
    fig, ax = plt.subplots(figsize=(8.4, 4.6), layout="constrained")
    ax.bar(names, values, color="#536dfe", width=0.62)
    ax.set_title(title, loc="left", fontweight="bold", color="#162239")
    ax.set_ylabel("Recorded value")
    ax.grid(axis="y", color="#e7ebf3", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", labelrotation=12, colors="#64748b")
    ax.tick_params(axis="y", colors="#64748b")
    for index, value in enumerate(values):
        ax.text(index, value, f"{value:.4g}", ha="center", va="bottom", fontsize=8)
    fig.savefig(destination, dpi=170, facecolor="white")
    plt.close(fig)


def _experiment_id(client: MlflowClient, name: str) -> str:
    existing = client.get_experiment_by_name(name)
    if existing is not None:
        return existing.experiment_id
    return client.create_experiment(name)


def _find_import(client: MlflowClient, experiment_id: str, key: str):
    runs = client.search_runs(
        [experiment_id],
        filter_string=f"tags.`acss.import.key` = '{key}'",
        run_view_type=ViewType.ACTIVE_ONLY,
        max_results=1,
    )
    return runs[0] if runs else None


def _recover_complete_import(client: MlflowClient, run, spec: EvidenceRun) -> None:
    """Finish a run interrupted after its evidence was fully logged.

    An incomplete run is never silently accepted or overwritten. This recovery
    is limited to a RUNNING import whose expected metrics, parameters, tags and
    aggregate artifacts are already present.
    """
    if run.info.status == "FINISHED":
        return
    if run.info.status != "RUNNING":
        raise RuntimeError(
            f"Import key {spec.key!r} already exists with status {run.info.status}; "
            "preserving it without retrying or overwriting."
        )

    expected_params = {
        key: value if isinstance(value, (str, int, float, bool)) else json.dumps(value, sort_keys=True)
        for key, value in spec.params.items()
    }
    if any(run.data.params.get(key) != str(value) for key, value in expected_params.items()):
        raise RuntimeError(f"Import key {spec.key!r} has incomplete or inconsistent parameters; preserving it.")
    if any(run.data.metrics.get(key) != value for key, value in spec.metrics.items()):
        raise RuntimeError(f"Import key {spec.key!r} has incomplete or inconsistent metrics; preserving it.")
    required_tags = {
        "record_type": "historical_evidence_import",
        "evaluation_type": "historical_import",
        "source_chapter": spec.chapter,
        "source_report": spec.source,
        "evaluation_scope": spec.scope,
        "dataset_provenance": spec.provenance,
    }
    if any(run.data.tags.get(key) != value for key, value in required_tags.items()):
        raise RuntimeError(f"Import key {spec.key!r} has incomplete or inconsistent provenance tags; preserving it.")

    expected_artifacts = (
        ("evidence", "evidence/aggregate_evaluation_evidence.json"),
        ("visualizations", "visualizations/aggregate_metrics.png"),
    ) if spec.metrics else (("evidence", "evidence/aggregate_evaluation_evidence.json"),)
    for directory, expected_path in expected_artifacts:
        artifacts = client.list_artifacts(run.info.run_id, directory)
        if not any(item.path == expected_path for item in artifacts):
            raise RuntimeError(f"Import key {spec.key!r} is missing an expected aggregate artifact; preserving it.")

    client.set_terminated(run.info.run_id, status="FINISHED")
    if client.get_run(run.info.run_id).info.status != "FINISHED":
        raise RuntimeError(f"Import key {spec.key!r} could not be finalized; preserving it.")


def _log_run(client: MlflowClient, spec: EvidenceRun, code: dict[str, str]) -> tuple[str, bool]:
    experiment_id = _experiment_id(client, spec.experiment)
    existing = _find_import(client, experiment_id, spec.key)
    if existing is not None:
        _recover_complete_import(client, existing, spec)
        duration_note = "MLflow elapsed time is import duration, not model training duration"
        if existing.data.tags.get("acss.import.duration_semantics") != duration_note:
            client.set_tag(existing.info.run_id, "acss.import.duration_semantics", duration_note)
        return existing.info.run_id, False

    tags = {
        "record_type": "historical_evidence_import",
        "evaluation_type": "historical_import",
        "source_chapter": spec.chapter,
        "source_report": spec.source,
        "evaluation_scope": spec.scope,
        "dataset_provenance": spec.provenance,
        "acss.import.key": spec.key,
        "acss.import.timestamp_semantics": "MLflow start time is import time, not original experiment time",
        "acss.import.duration_semantics": "MLflow elapsed time is import duration, not model training duration",
        **code,
        **spec.tags,
    }
    if spec.provenance.startswith("kaggle-v8"):
        tags.update({"dataset_license": "unverified", "redistribution": "not approved"})

    with mlflow.start_run(experiment_id=experiment_id, run_name=spec.name) as run:
        mlflow.set_tags(tags)
        safe_params = {key: value if isinstance(value, (str, int, float, bool)) else json.dumps(value, sort_keys=True) for key, value in spec.params.items()}
        safe_params.update(code)
        if safe_params:
            mlflow.log_params(safe_params)
        for key, value in spec.metrics.items():
            if isinstance(value, bool) or not math.isfinite(float(value)):
                raise ValueError(f"Non-finite metric rejected: {key}")
        if spec.metrics:
            mlflow.log_metrics(spec.metrics)

        with tempfile.TemporaryDirectory(prefix="acss-mlflow-evidence-") as temp:
            temp_path = Path(temp)
            evidence = {
                "record_type": "historical aggregate evidence import",
                "source_chapter": spec.chapter,
                "source_report": spec.source,
                "evaluation_scope": spec.scope,
                "dataset_provenance": spec.provenance,
                "metrics": spec.metrics,
                "parameters": safe_params,
                "code_provenance": code,
                "original_training_timestamp": None,
                "original_training_timestamp_semantics": "unavailable; run start time is import time",
                "import_duration_semantics": "MLflow elapsed time is import duration, not model training duration",
                "note": "Imported from cited project documentation; run time fields describe import activity, not the original experiment.",
            }
            evidence_path = temp_path / "aggregate_evaluation_evidence.json"
            evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True), encoding="utf-8")
            client.log_artifact(run.info.run_id, str(evidence_path), artifact_path="evidence")
            if spec.metrics:
                chart_path = temp_path / "aggregate_metrics.png"
                _plot(spec.metrics, f"{spec.name}\nHistorical aggregate evidence · {spec.scope}", chart_path)
                client.log_artifact(run.info.run_id, str(chart_path), artifact_path="visualizations")
    return run.info.run_id, True


def _log_target(client: MlflowClient, model: str, reference: float, target: float, scope: str, code: dict[str, str]) -> tuple[str, bool]:
    experiment_id = _experiment_id(client, "acss_performance_targets")
    key = f"illustrative:target:{model.casefold().replace(' ', '-')}:v1"
    existing = _find_import(client, experiment_id, key)
    if existing is not None:
        duration_note = "MLflow elapsed time is target import duration, not model training duration"
        if existing.data.tags.get("acss.import.duration_semantics") != duration_note:
            client.set_tag(existing.info.run_id, "acss.import.duration_semantics", duration_note)
        return existing.info.run_id, False
    with mlflow.start_run(experiment_id=experiment_id, run_name=f"Illustrative target · {model}") as run:
        mlflow.set_tags({
            "record_type": "illustrative_performance_target",
            "evaluation_type": "illustrative",
            "data_origin": "synthetic",
            "measured": "false",
            "production_approved": "false",
            "historical_reference_scope": scope,
            "model_family": model,
            "acss.import.key": key,
            "acss.import.timestamp_semantics": "MLflow start time is target import time, not evaluation time",
            "acss.import.duration_semantics": "MLflow elapsed time is target import duration, not model training duration",
            **code,
        })
        mlflow.log_params({"historical_reference_f1": reference, "target_f1": target})
        mlflow.log_metric("target_f1", target)
        with tempfile.TemporaryDirectory(prefix="acss-mlflow-target-") as temp:
            path = Path(temp) / "illustrative_target.json"
            path.write_text(json.dumps({
                "model": model,
                "historical_reference_f1": reference,
                "historical_reference_scope": scope,
                "target_f1": target,
                "measured": False,
                "production_approved": False,
                "note": "Illustrative projection only; target_f1 is not a measured evaluation metric.",
            }, indent=2), encoding="utf-8")
            client.log_artifact(run.info.run_id, str(path), artifact_path="targets")
            chart = Path(temp) / "illustrative_target.png"
            _plot({"historical reference": reference, "illustrative target": target}, f"Illustrative target · {model}\nNot measured · reference scope: {scope}", chart)
            client.log_artifact(run.info.run_id, str(chart), artifact_path="targets")
    return run.info.run_id, True


def import_evidence(tracking_uri: str) -> dict[str, Any]:
    parsed = urlparse(tracking_uri)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"} or parsed.username or parsed.password:
        raise ValueError("Only a credential-free loopback MLflow HTTP tracking URI is permitted")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    for name in EXPERIMENTS:
        _experiment_id(client, name)

    code = _code_provenance()
    imports: list[dict[str, Any]] = []
    for spec in HISTORICAL_RUNS:
        run_id, created = _log_run(client, spec, code)
        imports.append({"experiment": spec.experiment, "name": spec.name, "run_id": run_id, "created": created})
    targets: list[dict[str, Any]] = []
    for model, reference, target, scope in TARGETS:
        run_id, created = _log_target(client, model, reference, target, scope, code)
        targets.append({"model": model, "run_id": run_id, "created": created, "target_f1": target})
    return {
        "tracking_uri": tracking_uri,
        "experiments": {name: client.get_experiment_by_name(name).experiment_id for name in EXPERIMENTS},
        "historical_runs": imports,
        "historical_created": sum(item["created"] for item in imports),
        "illustrative_target_runs": targets,
        "targets_created": sum(item["created"] for item in targets),
        "code_provenance": code,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", required=True)
    args = parser.parse_args()
    print(json.dumps(import_evidence(args.tracking_uri), indent=2))


if __name__ == "__main__":
    main()
