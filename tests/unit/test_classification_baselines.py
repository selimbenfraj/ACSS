from __future__ import annotations

from pathlib import Path

from ai_engine.classification.baselines import (
    BASELINE_ORDER,
    calculate_classification_metrics,
    evaluate_baseline,
    fit_baseline_candidates,
    select_baseline,
)
from ai_engine.classification.data import TextClassificationSplit
from ai_engine.classification.predict import load_classifier, save_classifier
from ai_engine.classification.preprocessing import TfidfSvmConfig


def _splits() -> tuple[TextClassificationSplit, TextClassificationSplit]:
    train_texts = (
        "incident network outage alert qzxvsynthetic741@example.test",
        "incident server outage alarm https://qzxvhost741.test/report",
        "request account access new account",
        "request account permission new permission",
        "problem recurring database failure recurring database",
        "problem recurring service defect recurring service",
        "change planned deployment release planned deployment",
        "change scheduled maintenance release scheduled maintenance",
    )
    train_labels = (
        "Incident", "Incident", "Request", "Request",
        "Problem", "Problem", "Change", "Change",
    )
    validation_texts = (
        "incident validationonlyterm outage alert",
        "request validationonlyterm access permission",
        "problem validationonlyterm database failure",
        "change validationonlyterm deployment release",
    )
    validation_labels = ("Incident", "Request", "Problem", "Change")
    return (
        TextClassificationSplit(train_texts, train_labels),
        TextClassificationSplit(validation_texts, validation_labels),
    )


def test_all_baselines_train_only_on_train_and_return_validation_metrics() -> None:
    train, validation = _splits()
    candidates = fit_baseline_candidates(
        train,
        validation,
        config=TfidfSvmConfig(max_features=500, min_df=1),
    )

    assert tuple(candidates) == BASELINE_ORDER
    for candidate in candidates.values():
        assert candidate.duration_seconds >= 0
        assert set(candidate.validation_metrics) >= {
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted",
            "per_class",
            "confusion_matrix",
            "classification_report",
        }
        vocabulary = candidate.model.named_steps["tfidf"].vocabulary_
        assert "validationonlyterm" not in vocabulary
        assert "qzxvsynthetic741" not in vocabulary
        assert "qzxvhost741" not in vocabulary
        assert candidate.model.named_steps["pii"].version == "1.0.0"


def test_selection_uses_validation_macro_f1_then_accuracy_and_fixed_tie_order() -> None:
    train, validation = _splits()
    candidates = fit_baseline_candidates(
        train, validation, config=TfidfSvmConfig(max_features=500, min_df=1)
    )
    selected = select_baseline(candidates)
    expected = max(
        candidates.values(),
        key=lambda candidate: (
            candidate.validation_metrics["f1_macro"],
            candidate.validation_metrics["accuracy"],
            -(
                ("LinearSVC", "LogisticRegression", "MultinomialNB", "DummyClassifier")
                .index(candidate.name)
            ),
        ),
    )
    assert selected.name == expected.name


def test_metric_contract_uses_fixed_label_order_and_supports_language_subsets() -> None:
    result = calculate_classification_metrics(
        ["Incident", "Incident"], ["Incident", "Request"]
    )
    assert result["labels"] == ["Change", "Incident", "Problem", "Request"]
    assert result["confusion_matrix"] == [
        [0, 0, 0, 0],
        [0, 1, 0, 1],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]
    assert result["accuracy"] == 0.5
    assert set(result["per_class"]) == set(result["labels"])


def test_selected_pipeline_serialization_preserves_prediction_and_anonymizer(
    tmp_path: Path,
) -> None:
    train, validation = _splits()
    candidates = fit_baseline_candidates(
        train, validation, config=TfidfSvmConfig(max_features=500, min_df=1)
    )
    selected = select_baseline(candidates)
    before, _ = evaluate_baseline(selected.model, validation)
    artifact = save_classifier(selected.model, tmp_path / "selected.joblib")
    loaded = load_classifier(artifact)
    after, _ = evaluate_baseline(loaded, validation)

    assert loaded.named_steps["pii"].version == "1.0.0"
    assert after["confusion_matrix"] == before["confusion_matrix"]
    assert after["classification_report"] == before["classification_report"]
