import pytest
pytest.importorskip("mlflow")

from mlops.evaluation.anomaly_metrics import evaluate_anomalies
from mlops.evaluation.classification_metrics import evaluate_classification
from mlops.evaluation.rag_metrics import evaluate_retrieval
from mlops.mlflow.registry import validate_metrics
from mlops.monitoring.thresholds import MonitoringThresholds, investigations_required


def test_classification_metrics_are_computed_from_supplied_labels():
    result = evaluate_classification(["a", "b", "b"], ["a", "a", "b"])
    assert result["accuracy"] == 2 / 3
    assert "f1_macro" in result
    assert result["confusion_matrix"] == [[1, 0], [1, 1]]


def test_anomaly_latency_is_omitted_when_not_observed():
    result = evaluate_anomalies([0, 0, 1, 1], [0, 1, 1, 1])
    assert result["false_positive_rate"] == 0.5
    assert "detection_latency_seconds" not in result


def test_anomaly_false_positive_rate_is_omitted_without_negative_examples():
    result = evaluate_anomalies([1, 1], [0, 1])
    assert "false_positive_rate" not in result


def test_rag_metrics_require_relevance_labels_and_can_add_measured_quality():
    result = evaluate_retrieval(
        {"q1": {"doc-a"}},
        {"q1": ["doc-a", "doc-b"]},
        k=2,
        citation_correctness=[True, False],
        groundedness_scores=[0.8, 1.0],
        generation_latencies_seconds=[0.2, 0.4],
    )
    assert result["retrieval_recall_at_2"] == 1.0
    assert result["mrr"] == 1.0
    assert result["citation_accuracy"] == 0.5
    assert result["groundedness"] == 0.9


def test_rag_citation_correctness_requires_boolean_judgments():
    with pytest.raises(ValueError, match="boolean judgments"):
        evaluate_retrieval(
            {"q1": {"doc-a"}},
            {"q1": ["doc-a"]},
            k=1,
            citation_correctness=[1],
        )


def test_registry_validation_rejects_missing_or_below_threshold_metrics():
    try:
        validate_metrics({"f1_macro": 0.6}, {"f1_macro": 0.7, "accuracy": 0.5})
    except ValueError as exc:
        assert "below required minimum" in str(exc)
        assert "missing required metric" in str(exc)
    else:
        raise AssertionError("invalid metrics must not pass registry validation")


def test_monitoring_requests_investigation_only_for_configured_observations():
    thresholds = MonitoringThresholds(
        classification_macro_f1_minimum=0.8,
        model_latency_ms_maximum=250,
    )
    reasons = investigations_required(
        {"classification_macro_f1": 0.7, "model_latency_ms": 180}, thresholds
    )
    assert reasons == ["classification_macro_f1=0.7 is below 0.8"]
