from __future__ import annotations

import math

import pytest

from mlops.evaluation.acceptance import (
    FinalEvaluationEvidence,
    evaluate_final_test_acceptance,
)


def _evidence(**overrides):
    values = {
        "metrics": {
            "accuracy": 0.8,
            "precision_macro": 0.8,
            "recall_macro": 0.8,
            "f1_macro": 0.8,
            "f1_weighted": 0.8,
        },
        "metric_minimums": {"f1_macro": 0.7},
        "dataset_provenance": "synthetic-test-fixture",
        "dataset_version": "synthetic-v1",
        "evaluation_split": "test",
        "protocol_frozen": True,
        "evaluation_count": 1,
        "test_used_for_selection": False,
        "test_used_for_calibration": False,
    }
    values.update(overrides)
    return FinalEvaluationEvidence(**values)


def test_final_evaluation_accepts_complete_frozen_synthetic_evidence():
    decision = evaluate_final_test_acceptance(_evidence())

    assert decision.accepted is True
    assert decision.reasons == ()
    assert decision.dataset_provenance == "synthetic-test-fixture"
    assert decision.metrics["f1_macro"] == 0.8


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"evaluation_split": "validation"}, "requires the test split"),
        ({"protocol_frozen": False}, "was not frozen"),
        ({"evaluation_count": 2}, "exactly once"),
        ({"test_used_for_selection": True}, "model selection"),
        ({"test_used_for_calibration": True}, "calibration"),
        ({"metrics": {"accuracy": 0.8}}, "missing required metrics"),
        (
            {
                "metrics": {
                    "accuracy": 0.8,
                    "precision_macro": 0.8,
                    "recall_macro": 0.8,
                    "f1_macro": 0.6,
                    "f1_weighted": 0.8,
                }
            },
            "below required minimum",
        ),
    ],
)
def test_final_evaluation_rejects_invalid_evidence(overrides, reason):
    decision = evaluate_final_test_acceptance(_evidence(**overrides))

    assert decision.accepted is False
    assert any(reason in item for item in decision.reasons)


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -0.1, 1.1, True])
def test_final_evaluation_rejects_invalid_metric_values(invalid):
    metrics = dict(_evidence().metrics)
    metrics["f1_macro"] = invalid
    decision = evaluate_final_test_acceptance(_evidence(metrics=metrics))

    assert decision.accepted is False
    assert any("f1_macro" in reason for reason in decision.reasons)


@pytest.mark.parametrize(
    "overrides",
    [
        {"metric_minimums": {}},
        {"metric_minimums": {"f1_macro": 1.1}},
        {"metric_minimums": {"unknown_metric": 0.5}},
        {"dataset_provenance": " "},
        {"dataset_version": ""},
        {"metrics": None},
        {"metric_minimums": None},
    ],
)
def test_final_evaluation_rejects_missing_or_invalid_policy(overrides):
    with pytest.raises(ValueError):
        evaluate_final_test_acceptance(_evidence(**overrides))
