from __future__ import annotations

import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline

from ai_engine.classification.data import (
    EXPECTED_LABELS,
    load_classification_splits,
    write_classification_csv,
)
from ai_engine.classification.evaluate import REQUIRED_METRICS, evaluate_classifier
from ai_engine.classification.predict import load_classifier, predict_text, save_classifier
from ai_engine.classification.preprocessing import (
    TfidfSvmConfig,
    build_tfidf_svm_pipeline,
)
from ai_engine.classification.train import train_classifier


def _rows() -> list[dict[str, str]]:
    samples = []
    for label in sorted(EXPECTED_LABELS):
        for index in range(2):
            samples.append(
                {
                    "ticket_id": f"fixture-{label}-{index}",
                    "ticket_text": f"common support {label.lower()} token{index}",
                    "type": label,
                    "queue": "fixture",
                    "priority": "medium",
                    "language": "en",
                    "business_type": "fixture",
                }
            )
    return samples


def _write_splits(directory, rows=None):
    directory.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows or _rows())
    for name in ("train", "validation", "test"):
        split_frame = frame.copy()
        split_frame["ticket_id"] = split_frame["ticket_id"] + f"-{name}"
        split_frame["ticket_text"] = split_frame["ticket_text"].map(
            lambda text: f"{text} {name}"
            if isinstance(text, str) and text.strip()
            else text
        )
        write_classification_csv(split_frame, directory / f"{name}.csv")
    return frame


def test_load_classification_splits_returns_sklearn_ready_text_and_labels(tmp_path):
    _write_splits(tmp_path)

    data = load_classification_splits(tmp_path)

    assert len(data.train.texts) == len(data.train.labels) == 8
    assert set(data.train.labels) == EXPECTED_LABELS
    assert data.validation.texts[0].startswith("common support")


def test_loader_rejects_missing_required_columns_without_echoing_ticket_text(tmp_path):
    rows = _rows()
    rows[0]["ticket_text"] = "sensitive fixture phrase"
    frame = pd.DataFrame(rows).drop(columns="ticket_text")
    for name in ("train", "validation", "test"):
        frame.to_csv(tmp_path / f"{name}.csv", index=False)

    with pytest.raises(ValueError, match="missing required columns") as error:
        load_classification_splits(tmp_path)

    assert "sensitive fixture phrase" not in str(error.value)


def test_loader_rejects_unknown_labels(tmp_path):
    rows = _rows()
    rows[0]["type"] = "Unknown"
    _write_splits(tmp_path, rows)

    with pytest.raises(ValueError, match="unknown labels"):
        load_classification_splits(tmp_path)


def test_loader_rejects_missing_values(tmp_path):
    rows = _rows()
    rows[0]["ticket_text"] = None
    _write_splits(tmp_path, rows)

    with pytest.raises(ValueError, match="missing values"):
        load_classification_splits(tmp_path)


def test_loader_rejects_empty_text_and_duplicate_ids(tmp_path):
    rows = _rows()
    rows[0]["ticket_text"] = "   "
    _write_splits(tmp_path, rows)
    with pytest.raises(ValueError, match="blank texts"):
        load_classification_splits(tmp_path)

    rows = _rows()
    rows[1]["ticket_id"] = rows[0]["ticket_id"]
    _write_splits(tmp_path, rows)
    with pytest.raises(ValueError, match="duplicate IDs"):
        load_classification_splits(tmp_path)


def test_loader_rejects_cross_split_id_or_text_overlap(tmp_path):
    frame = pd.DataFrame(_rows())
    _write_splits(tmp_path)
    validation = frame.copy()
    validation["ticket_id"] += "-validation"
    validation["ticket_text"] += " validation"
    validation.loc[0, "ticket_id"] = "different-id"
    validation.loc[0, "ticket_text"] = f"{frame.loc[0, 'ticket_text']} train"
    validation.to_csv(tmp_path / "validation.csv", index=False)

    with pytest.raises(ValueError, match="share 1 ticket texts"):
        load_classification_splits(tmp_path)

    validation.loc[0, "ticket_text"] = "different text"
    validation.loc[0, "ticket_id"] = f"{frame.loc[0, 'ticket_id']}-train"
    validation.to_csv(tmp_path / "validation.csv", index=False)
    with pytest.raises(ValueError, match="share 1 ticket IDs"):
        load_classification_splits(tmp_path)


def test_pipeline_fits_tfidf_on_training_text_only():
    train_texts = [
        f"common {label.lower()} trainword{index}"
        for label in sorted(EXPECTED_LABELS)
        for index in range(2)
    ]
    train_labels = [label for label in sorted(EXPECTED_LABELS) for _ in range(2)]
    validation_texts = ["common validationonlytoken"]

    model = build_tfidf_svm_pipeline(TfidfSvmConfig(min_df=1))
    model.fit(train_texts, train_labels)

    vocabulary = model.named_steps["tfidf"].vocabulary_
    assert "validationonlytoken" not in vocabulary
    assert model.predict(validation_texts).shape == (1,)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_features": True},
        {"min_df": 1.5},
        {"ngram_range": [1, 2]},
        {"max_df": True},
        {"c": float("nan")},
        {"random_state": None},
        {"sublinear_tf": 1},
    ],
)
def test_configuration_rejects_invalid_hyperparameter_types_or_values(kwargs):
    with pytest.raises(ValueError):
        TfidfSvmConfig(**kwargs)


def test_train_returns_fitted_pipeline_and_actual_metadata():
    rows = _rows()

    result = train_classifier(
        [row["ticket_text"] for row in rows],
        [row["type"] for row in rows],
    )

    assert isinstance(result.model, Pipeline)
    assert result.sample_count == len(rows)
    assert result.duration_seconds >= 0
    assert result.config.to_dict()["random_state"] == 42
    model_params = result.model.get_params(deep=True)
    assert model_params["tfidf__max_features"] == result.config.max_features
    assert model_params["tfidf__ngram_range"] == result.config.ngram_range
    assert model_params["classifier__C"] == result.config.c
    assert model_params["classifier__random_state"] == result.config.random_state


def test_evaluation_returns_all_contract_metrics_and_aggregate_artifacts():
    rows = _rows()
    result = train_classifier(
        [row["ticket_text"] for row in rows],
        [row["type"] for row in rows],
    )

    evaluation = evaluate_classifier(
        result.model,
        [r["ticket_text"] for r in rows],
        [r["type"] for r in rows],
    )

    assert tuple(name for name in evaluation if name in REQUIRED_METRICS) == REQUIRED_METRICS
    assert all(0 <= evaluation[name] <= 1 for name in REQUIRED_METRICS)
    assert evaluation["classification_report"]
    assert len(evaluation["confusion_matrix"]) == len(EXPECTED_LABELS)
    expected_order = sorted(EXPECTED_LABELS)
    assert evaluation["labels"] == expected_order
    assert list(evaluation["classification_report"])[: len(expected_order)] == expected_order
    assert sum(map(sum, evaluation["confusion_matrix"])) == len(rows)


def test_evaluation_rejects_missing_or_misaligned_inputs():
    model = build_tfidf_svm_pipeline()
    with pytest.raises(ValueError, match="must not be empty"):
        evaluate_classifier(model, [], [])
    with pytest.raises(ValueError, match="equal lengths"):
        evaluate_classifier(model, ["a text"], ["Incident", "Request"])


def test_evaluation_rejects_missing_or_unknown_class_labels():
    rows = _rows()
    result = train_classifier(
        [row["ticket_text"] for row in rows],
        [row["type"] for row in rows],
    )
    texts = [row["ticket_text"] for row in rows]

    with pytest.raises(ValueError, match="missing labels"):
        evaluate_classifier(result.model, texts[:-2], [row["type"] for row in rows[:-2]])

    labels = [row["type"] for row in rows]
    labels[0] = "Unknown"
    with pytest.raises(ValueError, match="unknown labels"):
        evaluate_classifier(result.model, texts, labels)


def test_pipeline_serialization_reload_and_raw_text_prediction(tmp_path):
    rows = _rows()
    result = train_classifier(
        [row["ticket_text"] for row in rows],
        [row["type"] for row in rows],
    )
    artifact = save_classifier(result.model, tmp_path / "models" / "classifier.joblib")

    loaded = load_classifier(artifact)
    prediction = predict_text(loaded, "common support incident token0")

    assert artifact.is_file()
    assert prediction in EXPECTED_LABELS


def test_unfitted_pipeline_cannot_be_saved(tmp_path):
    with pytest.raises(NotFittedError):
        save_classifier(
            build_tfidf_svm_pipeline(),
            tmp_path / "unfitted.joblib",
        )


def test_prediction_rejects_blank_input_without_echoing_input():
    model = build_tfidf_svm_pipeline()

    with pytest.raises(ValueError, match="non-empty string") as error:
        predict_text(model, "   ")

    assert "ticket" not in str(error.value).lower()
