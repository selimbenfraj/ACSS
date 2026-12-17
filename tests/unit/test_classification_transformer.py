from __future__ import annotations

import json

import pandas as pd
import pytest

from ai_engine.classification.transformer import (
    EarlyStoppingState,
    EncodedClassificationDataset,
    ID2LABEL,
    LABEL2ID,
    TransformerTrainingConfig,
    assert_prediction_equivalence,
    best_validation_checkpoint,
    calculate_language_metrics,
    calculate_transformer_metrics,
    early_stopping_state_from_history,
    prediction_records,
    save_pretrained_artifacts,
    tokenize_texts,
    trainer_metric_scalars,
    update_early_stopping_state,
    valid_resume_checkpoint,
    validate_language_alignment,
    validate_language_join,
    validate_labels,
)
from scripts.evaluate_xlmr_checkpoint import latest_trainer_checkpoint
from scripts.package_chapter29_colab import _bundle_destination


class FakeTokenizer:
    def __call__(self, texts, **kwargs):
        assert kwargs == {"truncation": True, "max_length": 16, "padding": False}
        return {"input_ids": [[i + 1] for i, _ in enumerate(texts)]}


def test_fixed_label_mapping_and_training_configuration():
    assert list(LABEL2ID) == ["Change", "Incident", "Problem", "Request"]
    assert {value: key for key, value in LABEL2ID.items()} == ID2LABEL
    assert validate_labels(["Change", "Incident", "Problem", "Request"]) == [0, 1, 2, 3]
    assert TransformerTrainingConfig().seed == 42
    with pytest.raises(ValueError):
        TransformerTrainingConfig(model_identifier="another-model")
    with pytest.raises(ValueError):
        TransformerTrainingConfig(max_epochs=6)
    with pytest.raises(ValueError):
        TransformerTrainingConfig(batch_size=0)


def test_tokenizer_and_encoded_dataset_do_not_retain_source_text():
    encoded = tokenize_texts(
        FakeTokenizer(), ["synthetic one", "synthetic two"], max_sequence_length=16
    )
    dataset = EncodedClassificationDataset(encoded, [0, 1])
    assert dataset[1] == {"input_ids": [2], "labels": 1}
    assert not hasattr(dataset, "texts")
    with pytest.raises(ValueError):
        tokenize_texts(FakeTokenizer(), [" "], max_sequence_length=16)


def test_metrics_and_language_metrics_are_aggregated():
    labels = ["Change", "Incident", "Problem", "Request"]
    metrics = calculate_transformer_metrics(labels, labels)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1_macro"] == 1.0
    assert len(metrics["confusion_matrix"]) == 4
    per_language = calculate_language_metrics(labels, labels, ["fr"] * 4)
    assert per_language["fr"]["macro_f1"] == 1.0
    partial = calculate_language_metrics(labels[:2], labels[:2], ["en"] * 2)
    assert partial["en"]["macro_f1"] is None


def test_metrics_handle_absent_classes_in_small_eval_batches():
    metrics = calculate_transformer_metrics(
        ["Change", "Incident", "Change"],
        ["Change", "Incident", "Incident"],
    )
    assert metrics["labels"] == ["Change", "Incident", "Problem", "Request"]
    assert metrics["classification_report"]["Problem"]["f1-score"] == 0.0
    assert metrics["classification_report"]["Request"]["precision"] == 0.0
    assert len(metrics["confusion_matrix"]) == 4
    scalars = trainer_metric_scalars(metrics)
    assert scalars["class_Problem_f1"] == 0.0
    assert scalars["class_Request_precision"] == 0.0


def test_early_stopping_and_checkpoint_selection():
    state, stop = update_early_stopping_state(
        EarlyStoppingState(), 0.7, epoch=1, patience=2
    )
    assert not stop and state.best_epoch == 1
    state, stop = update_early_stopping_state(state, 0.6, epoch=2, patience=2)
    assert not stop
    state, stop = update_early_stopping_state(state, 0.6, epoch=3, patience=2)
    assert stop
    history = [
        {"epoch": 1.0, "eval_f1_macro": 0.5},
        {"epoch": 2.0, "eval_f1_macro": 0.8},
        {"epoch": 3.0, "eval_f1_macro": 0.8},
    ]
    assert best_validation_checkpoint(history)["epoch"] == 2.0
    resumed_state = early_stopping_state_from_history(history, patience=2)
    assert resumed_state.best_epoch == 2
    assert resumed_state.epochs_without_improvement == 1
    assert early_stopping_state_from_history([], patience=2) == EarlyStoppingState()
    with pytest.raises(ValueError):
        best_validation_checkpoint([])


def test_language_mapping_requires_exact_id_and_label_join():
    split = pd.DataFrame({"ticket_id": ["1", "2"], "type": ["Change", "Request"]})
    metadata = pd.DataFrame(
        {
            "ticket_id": ["2", "1"],
            "type": ["Request", "Change"],
            "language": ["fr", "en"],
        }
    )
    assert validate_language_join(split, metadata) == ("en", "fr")
    bad = metadata.copy()
    bad.loc[0, "type"] = "Incident"
    with pytest.raises(ValueError):
        validate_language_join(split, bad)


def test_id_free_language_alignment_checks_order_and_labels():
    split = pd.DataFrame({"type": ["Change", "Request"]})
    metadata = pd.DataFrame(
        {"row_index": [0, 1], "type": ["Change", "Request"], "language": ["fr", "en"]}
    )
    assert validate_language_alignment(split, metadata) == ("fr", "en")
    metadata.loc[1, "row_index"] = 0
    with pytest.raises(ValueError):
        validate_language_alignment(split, metadata)
    metadata.loc[1, "row_index"] = 1
    metadata.loc[1, "type"] = "Incident"
    with pytest.raises(ValueError):
        validate_language_alignment(split, metadata)


def test_prediction_records_exclude_ids_and_text():
    records = prediction_records(["Change"], ["Request"], ["fr"])
    assert records == [
        {
            "row_index": 0,
            "true_label": "Change",
            "predicted_label": "Request",
            "language": "fr",
        }
    ]
    assert "ticket_id" not in records[0] and "ticket_text" not in records[0]


def test_resume_checkpoint_and_pretrained_export_are_guarded(tmp_path):
    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    for name in (
        "trainer_state.json",
        "optimizer.pt",
        "scheduler.pt",
        "model.safetensors",
    ):
        (checkpoint / name).write_bytes(b"synthetic")
    assert valid_resume_checkpoint(checkpoint)
    assert not valid_resume_checkpoint(tmp_path)

    class Model:
        def save_pretrained(self, path, safe_serialization):
            assert safe_serialization is True
            (path / "model.safetensors").write_text("synthetic", encoding="utf-8")

    class Tokenizer:
        def save_pretrained(self, path):
            (path / "tokenizer.json").write_text("{}", encoding="utf-8")

    exported = save_pretrained_artifacts(Model(), Tokenizer(), tmp_path / "model")
    assert (exported / "model.safetensors").is_file()
    assert (exported / "tokenizer.json").is_file()
    with pytest.raises(FileExistsError):
        save_pretrained_artifacts(Model(), Tokenizer(), exported)
    assert_prediction_equivalence([0, 1], [0, 1])
    with pytest.raises(RuntimeError):
        assert_prediction_equivalence([0], [1])


def test_recovery_evaluator_selects_latest_trainer_state(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    for step, score in ((100, 0.7), (200, 0.8)):
        checkpoint = checkpoint_dir / f"checkpoint-{step}"
        checkpoint.mkdir()
        (checkpoint / "training_args.bin").write_bytes(b"synthetic")
        (checkpoint / "trainer_state.json").write_text(
            json.dumps(
                {
                    "global_step": step,
                    "best_metric": 0.8,
                    "best_model_checkpoint": str(checkpoint_dir / "checkpoint-200"),
                    "log_history": [{"epoch": 1.0, "eval_f1_macro": score}],
                }
            ),
            encoding="utf-8",
        )
    checkpoint, state = latest_trainer_checkpoint(checkpoint_dir)
    assert checkpoint.name == "checkpoint-200"
    assert state["best_metric"] == 0.8


def test_packager_allows_a_new_named_bundle_without_overwriting_existing_files(
    tmp_path,
):
    output = tmp_path / "chapter29"
    output.mkdir()
    (output / "chapter29_colab_bundle.zip").write_bytes(b"preserve")
    destination = _bundle_destination(output, "chapter29_colab_bundle_metrics_fix.zip")
    assert destination.name == "chapter29_colab_bundle_metrics_fix.zip"
    assert (output / "chapter29_colab_bundle.zip").read_bytes() == b"preserve"
    with pytest.raises(FileExistsError):
        _bundle_destination(output, "chapter29_colab_bundle.zip")
    with pytest.raises(ValueError):
        _bundle_destination(output, "..\\overwrite.zip")


def test_language_join_errors_do_not_echo_identifiers():
    split = pd.DataFrame({"ticket_id": ["synthetic-secret-id"], "type": ["Change"]})
    metadata = pd.DataFrame({"ticket_id": [], "type": [], "language": []})
    with pytest.raises(ValueError) as error:
        validate_language_join(split, metadata)
    assert "synthetic-secret-id" not in str(error.value)
