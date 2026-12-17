"""Dependency-light contracts and utilities for XLM-R classification.

PyTorch and Transformers are imported only by the Colab training entry point, so
these validation helpers and tests run on CPU-only development environments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from ai_engine.classification.data import EXPECTED_LABELS


LABEL_NAMES = ("Change", "Incident", "Problem", "Request")
LABEL2ID = {label: index for index, label in enumerate(LABEL_NAMES)}
ID2LABEL = {index: label for label, index in LABEL2ID.items()}
MODEL_IDENTIFIER = "FacebookAI/xlm-roberta-base"


@dataclass(frozen=True)
class TransformerTrainingConfig:
    """Small reproducible fine-tuning configuration with a T4-safe default."""

    model_identifier: str = MODEL_IDENTIFIER
    batch_size: int = 2
    gradient_accumulation_steps: int = 8
    max_epochs: int = 5
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    max_sequence_length: int = 256
    seed: int = 42
    early_stopping_patience: int = 2
    optimizer: str = "adamw_torch"
    scheduler: str = "linear"
    gradient_checkpointing: bool = True
    dataloader_num_workers: int = 2

    def __post_init__(self) -> None:
        if self.model_identifier != MODEL_IDENTIFIER:
            raise ValueError("model_identifier must remain xlm-roberta-base")
        for name in (
            "batch_size",
            "gradient_accumulation_steps",
            "max_epochs",
            "max_sequence_length",
            "early_stopping_patience",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_epochs > 5:
            raise ValueError("max_epochs cannot exceed the Chapter 29 limit of 5")
        for name in ("learning_rate", "weight_decay"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be finite")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError(
                "learning_rate must be positive and weight_decay non-negative"
            )
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("seed must be a non-negative integer")
        if (
            isinstance(self.dataloader_num_workers, bool)
            or not isinstance(self.dataloader_num_workers, int)
            or self.dataloader_num_workers < 0
        ):
            raise ValueError("dataloader_num_workers must be a non-negative integer")
        if not isinstance(self.gradient_checkpointing, bool):
            raise ValueError("gradient_checkpointing must be a boolean")
        if self.optimizer != "adamw_torch" or self.scheduler != "linear":
            raise ValueError(
                "Chapter 29 fixes optimizer=adamw_torch and scheduler=linear"
            )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class EarlyStoppingState:
    best_score: float | None = None
    best_epoch: int | None = None
    epochs_without_improvement: int = 0


def validate_labels(labels: Sequence[str], *, require_all: bool = True) -> list[int]:
    if not labels or any(
        not isinstance(label, str) or label not in EXPECTED_LABELS for label in labels
    ):
        raise ValueError("Labels contain missing or unsupported classification classes")
    if require_all and set(labels) != EXPECTED_LABELS:
        raise ValueError("Split must contain all four expected classification labels")
    return [LABEL2ID[label] for label in labels]


def tokenize_texts(
    tokenizer: Any, texts: Sequence[str], *, max_sequence_length: int
) -> list[dict[str, list[int]]]:
    if not texts or any(
        not isinstance(text, str) or not text.strip() for text in texts
    ):
        raise ValueError("Texts must be non-empty strings")
    if (
        isinstance(max_sequence_length, bool)
        or not isinstance(max_sequence_length, int)
        or max_sequence_length < 1
    ):
        raise ValueError("max_sequence_length must be a positive integer")
    batch = tokenizer(
        list(texts),
        truncation=True,
        max_length=max_sequence_length,
        padding=False,
    )
    return [
        {key: [int(value) for value in values[index]] for key, values in batch.items()}
        for index in range(len(texts))
    ]


class EncodedClassificationDataset:
    """Minimal Trainer dataset; retains tokens and labels, never source text."""

    def __init__(
        self, encodings: Sequence[Mapping[str, Sequence[int]]], labels: Sequence[int]
    ) -> None:
        if len(encodings) == 0 or len(encodings) != len(labels):
            raise ValueError("Encodings and labels must be non-empty and equally sized")
        self.encodings = tuple(dict(row) for row in encodings)
        self.labels = tuple(int(label) for label in labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {**self.encodings[index], "labels": self.labels[index]}


def calculate_transformer_metrics(
    true_labels: Sequence[str], predicted_labels: Sequence[str]
) -> dict[str, Any]:
    if len(true_labels) != len(predicted_labels) or not true_labels:
        raise ValueError(
            "True and predicted labels must be non-empty and equally sized"
        )
    if not set(true_labels).issubset(EXPECTED_LABELS) or not set(
        predicted_labels
    ).issubset(EXPECTED_LABELS):
        raise ValueError("Metrics contain unsupported labels")
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=LABEL_NAMES,
        average="macro",
        zero_division=0,
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=LABEL_NAMES,
        average="weighted",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "classification_report": classification_report(
            true_labels,
            predicted_labels,
            labels=list(LABEL_NAMES),
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            true_labels, predicted_labels, labels=list(LABEL_NAMES)
        ).tolist(),
        "labels": list(LABEL_NAMES),
    }


def trainer_metric_scalars(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Flatten aggregate and per-class metrics into Trainer-safe scalar values."""
    required = (
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
    )
    missing = set(required) - metrics.keys()
    if missing:
        raise ValueError("Required classification metrics are missing")
    scalars = {name: float(metrics[name]) for name in required}
    report = metrics.get("classification_report")
    if not isinstance(report, Mapping):
        raise ValueError("Classification report is required")
    for label in LABEL_NAMES:
        values = report.get(label, {})
        if not isinstance(values, Mapping):
            raise ValueError("Per-class metric report is invalid")
        for source, suffix in (
            ("precision", "precision"),
            ("recall", "recall"),
            ("f1-score", "f1"),
        ):
            value = values.get(source, 0.0)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Per-class metric report contains a non-numeric value")
            scalars[f"class_{label}_{suffix}"] = float(value)
    return scalars


def update_early_stopping_state(
    state: EarlyStoppingState,
    score: float,
    *,
    epoch: int,
    patience: int,
) -> tuple[EarlyStoppingState, bool]:
    if not math.isfinite(score):
        raise ValueError("Validation Macro-F1 must be finite")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
        raise ValueError("epoch must be a positive integer")
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < 1:
        raise ValueError("patience must be a positive integer")
    if state.best_score is None or score > state.best_score:
        return EarlyStoppingState(score, epoch, 0), False
    failures = state.epochs_without_improvement + 1
    return EarlyStoppingState(
        state.best_score, state.best_epoch, failures
    ), failures >= patience


def early_stopping_state_from_history(
    history: Sequence[Mapping[str, Any]], *, patience: int
) -> EarlyStoppingState:
    """Reconstruct early-stopping state solely from a Trainer checkpoint history."""
    state = EarlyStoppingState()
    for row in history:
        score = row.get("eval_f1_macro")
        epoch_value = row.get("epoch")
        if score is None or epoch_value is None:
            continue
        epoch = max(1, int(round(float(epoch_value))))
        state, _ = update_early_stopping_state(
            state, float(score), epoch=epoch, patience=patience
        )
    return state


def best_validation_checkpoint(
    history: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    eligible = [
        row
        for row in history
        if row.get("eval_f1_macro") is not None
        and math.isfinite(float(row["eval_f1_macro"]))
    ]
    if not eligible:
        raise ValueError("No finite validation Macro-F1 checkpoint is available")
    return max(eligible, key=lambda row: float(row["eval_f1_macro"]))


def validate_language_join(
    split_rows: pd.DataFrame, language_metadata: pd.DataFrame
) -> tuple[str, ...]:
    required_split = {"ticket_id", "type"}
    required_metadata = {"ticket_id", "type", "language"}
    if not required_split.issubset(
        split_rows.columns
    ) or not required_metadata.issubset(language_metadata.columns):
        raise ValueError("Language join is missing required columns")
    if (
        split_rows["ticket_id"].isna().any()
        or split_rows["ticket_id"].duplicated().any()
    ):
        raise ValueError("Split IDs are missing or duplicated")
    if (
        language_metadata["ticket_id"].isna().any()
        or language_metadata["ticket_id"].duplicated().any()
    ):
        raise ValueError("Language metadata IDs are missing or duplicated")
    joined = split_rows[["ticket_id", "type"]].merge(
        language_metadata[["ticket_id", "type", "language"]],
        on="ticket_id",
        how="left",
        suffixes=("_split", "_metadata"),
        validate="one_to_one",
        indicator=True,
    )
    if (
        len(joined) != len(split_rows)
        or not joined["_merge"].eq("both").all()
        or not joined["type_split"].eq(joined["type_metadata"]).all()
        or joined["language"].isna().any()
        or joined["language"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError(
            "Language metadata failed exact one-to-one ID and label validation"
        )
    return tuple(joined["language"].astype(str))


def validate_language_alignment(
    split_rows: pd.DataFrame, language_rows: pd.DataFrame
) -> tuple[str, ...]:
    """Validate an ID-free, row-indexed language sidecar made by the packager."""
    required = {"row_index", "type", "language"}
    if not required.issubset(language_rows.columns) or "type" not in split_rows:
        raise ValueError("Language sidecar is missing required columns")
    if len(split_rows) != len(language_rows):
        raise ValueError("Language sidecar row count does not match split")
    try:
        indices = pd.to_numeric(language_rows["row_index"], errors="raise")
    except (TypeError, ValueError):
        raise ValueError("Language sidecar row indices are invalid") from None
    if indices.tolist() != list(range(len(split_rows))):
        raise ValueError(
            "Language sidecar row indices are not an exact ordered sequence"
        )
    if (
        not split_rows["type"]
        .reset_index(drop=True)
        .astype(str)
        .equals(language_rows["type"].reset_index(drop=True).astype(str))
        or language_rows["language"].isna().any()
        or language_rows["language"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError(
            "Language sidecar labels or language values do not match split"
        )
    return tuple(language_rows["language"].astype(str))


def calculate_language_metrics(
    true_labels: Sequence[str],
    predicted_labels: Sequence[str],
    languages: Sequence[str],
) -> dict[str, dict[str, Any]]:
    if (
        not (len(true_labels) == len(predicted_labels) == len(languages))
        or not true_labels
    ):
        raise ValueError("Language labels, predictions, and language values must align")
    output: dict[str, dict[str, Any]] = {}
    for language in sorted(set(languages)):
        positions = [i for i, code in enumerate(languages) if code == language]
        truths = [true_labels[i] for i in positions]
        predictions = [predicted_labels[i] for i in positions]
        accuracy = sum(a == b for a, b in zip(truths, predictions, strict=True)) / len(
            positions
        )
        row: dict[str, Any] = {"support": len(positions), "accuracy": float(accuracy)}
        if set(truths) == EXPECTED_LABELS:
            metrics = calculate_transformer_metrics(truths, predictions)
            row["macro_f1"] = float(metrics["f1_macro"])
            row["macro_f1_scope"] = "all four classes represented"
        else:
            row["macro_f1"] = None
            row["macro_f1_scope"] = (
                "not reported: one or more classes absent in this language subset"
            )
        output[language] = row
    return output


def prediction_records(
    true_labels: Sequence[str],
    predicted_labels: Sequence[str],
    languages: Sequence[str],
) -> list[dict[str, Any]]:
    if not (len(true_labels) == len(predicted_labels) == len(languages)):
        raise ValueError("Prediction columns must have equal lengths")
    return [
        {
            "row_index": index,
            "true_label": truth,
            "predicted_label": predicted,
            "language": languages[index],
        }
        for index, (truth, predicted) in enumerate(
            zip(true_labels, predicted_labels, strict=True)
        )
    ]


def valid_resume_checkpoint(path: str | Path) -> bool:
    checkpoint = Path(path)
    required = ("trainer_state.json", "optimizer.pt", "scheduler.pt")
    has_model = (checkpoint / "model.safetensors").is_file() or (
        checkpoint / "pytorch_model.bin"
    ).is_file()
    return (
        checkpoint.is_dir()
        and all((checkpoint / name).is_file() for name in required)
        and has_model
    )


def directory_size_bytes(path: str | Path) -> int:
    root = Path(path)
    if not root.is_dir():
        raise FileNotFoundError("Model directory does not exist")
    return sum(item.stat().st_size for item in root.rglob("*") if item.is_file())


def save_pretrained_artifacts(model: Any, tokenizer: Any, path: str | Path) -> Path:
    destination = Path(path)
    if destination.exists():
        raise FileExistsError("Model output directory already exists")
    destination.mkdir(parents=True)
    model.save_pretrained(destination, safe_serialization=True)
    tokenizer.save_pretrained(destination)
    return destination


def assert_prediction_equivalence(
    before_reload: Sequence[int], after_reload: Sequence[int]
) -> None:
    if list(before_reload) != list(after_reload):
        raise RuntimeError("Inference predictions changed after model reload")
