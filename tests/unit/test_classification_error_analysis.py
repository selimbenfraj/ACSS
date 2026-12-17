from __future__ import annotations

import json

import pytest

from ai_engine.classification.error_analysis import analyze_classification_errors


def test_error_analysis_returns_only_aggregates_and_class_language_breakdowns() -> None:
    private_examples = [
        "SYNTHETIC-PRIVATE-EMAIL-ALPHA contact@example.test",
        "SYNTHETIC-PRIVATE-PHONE-BETA +1 202 555 0102",
        "SYNTHETIC-PRIVATE-URL-GAMMA https://example.test/secret",
        "SYNTHETIC-PRIVATE-IP-DELTA 192.0.2.10",
    ]
    report = analyze_classification_errors(
        ["Incident", "Incident", "Problem", "Change"],
        ["Incident", "Problem", "Request", "Request"],
        languages=["en", "fr", "en", "fr"],
        texts=private_examples,
    )

    assert report["false_negatives_by_true_class"] == {
        "Change": 1,
        "Incident": 1,
        "Problem": 1,
        "Request": 0,
    }
    assert report["false_positives_by_predicted_class"] == {
        "Change": 0,
        "Incident": 0,
        "Problem": 1,
        "Request": 2,
    }
    assert report["by_language"]["en"]["support"] == 2
    assert set(report["by_character_length"]) == {"short_lt_80"}
    serialized = json.dumps(report)
    assert all(value not in serialized for text in private_examples for value in text.split())


def test_error_analysis_validates_aligned_inputs() -> None:
    with pytest.raises(ValueError, match="equally sized"):
        analyze_classification_errors(["Incident"], ["Request", "Problem"])
    with pytest.raises(ValueError, match="Language values"):
        analyze_classification_errors(
            ["Incident"], ["Incident"], languages=["en", "fr"]
        )
