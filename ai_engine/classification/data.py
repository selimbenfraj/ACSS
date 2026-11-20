"""Load and validate the prepared multilingual ticket classification splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "splits" / "multilingual_type"
EXPECTED_LABELS = frozenset({"Incident", "Request", "Problem", "Change"})
REQUIRED_COLUMNS = frozenset({"ticket_id", "ticket_text", "type"})


@dataclass(frozen=True)
class TextClassificationSplit:
    """Text and target values ready for a scikit-learn estimator."""

    texts: tuple[str, ...]
    labels: tuple[str, ...]


@dataclass(frozen=True)
class ClassificationSplits:
    """Validated train, validation, and test partitions."""

    train: TextClassificationSplit
    validation: TextClassificationSplit
    test: TextClassificationSplit


@dataclass(frozen=True)
class _LoadedSplit:
    """Validated public split plus private values used for leakage checks."""

    data: TextClassificationSplit
    ticket_ids: frozenset[str]
    ticket_texts: frozenset[str]


def _load_split(path: Path, split_name: str) -> _LoadedSplit:
    if not path.is_file():
        raise FileNotFoundError(f"{split_name} split file not found: {path}")

    try:
        frame = pd.read_csv(path, dtype="string")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError):
        raise ValueError(f"Could not read {split_name} split as a valid CSV") from None

    if frame.empty:
        raise ValueError(f"{split_name} split must not be empty")

    missing_columns = REQUIRED_COLUMNS - set(frame.columns)
    if missing_columns:
        names = ", ".join(sorted(missing_columns))
        raise ValueError(f"{split_name} split is missing required columns: {names}")

    missing_values = frame.isna().sum()
    missing_columns_with_values = missing_values[missing_values.gt(0)]
    if not missing_columns_with_values.empty:
        details = ", ".join(
            f"{column} ({int(count)})"
            for column, count in missing_columns_with_values.items()
        )
        raise ValueError(f"{split_name} split contains missing values: {details}")

    blank_text_count = int(frame["ticket_text"].str.strip().eq("").sum())
    blank_label_count = int(frame["type"].str.strip().eq("").sum())
    if blank_text_count or blank_label_count:
        raise ValueError(
            f"{split_name} split contains {blank_text_count} blank texts and "
            f"{blank_label_count} blank labels"
        )

    duplicate_ids = int(frame["ticket_id"].duplicated().sum())
    if duplicate_ids:
        raise ValueError(f"{split_name} split contains {duplicate_ids} duplicate IDs")

    observed_labels = set(frame["type"].astype(str))
    unknown_labels = observed_labels - EXPECTED_LABELS
    missing_labels = EXPECTED_LABELS - observed_labels
    if unknown_labels or missing_labels:
        problems = []
        if unknown_labels:
            problems.append(f"unknown labels: {', '.join(sorted(unknown_labels))}")
        if missing_labels:
            problems.append(f"missing labels: {', '.join(sorted(missing_labels))}")
        raise ValueError(f"{split_name} split has invalid labels ({'; '.join(problems)})")

    texts = tuple(frame["ticket_text"].astype(str))
    return _LoadedSplit(
        data=TextClassificationSplit(
            texts=texts,
            labels=tuple(frame["type"].astype(str)),
        ),
        ticket_ids=frozenset(frame["ticket_id"].astype(str)),
        ticket_texts=frozenset(texts),
    )


def load_classification_splits(
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> ClassificationSplits:
    """Load all multilingual-type splits from a configurable directory.

    Validation errors contain schema details only; ticket text and ticket IDs are
    never included in returned values, logs, or error messages.
    """
    split_dir = Path(data_dir).expanduser()
    loaded = {
        name: _load_split(split_dir / f"{name}.csv", name)
        for name in ("train", "validation", "test")
    }
    for field_name in ("ticket_ids", "ticket_texts"):
        for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
            overlap_count = len(
                getattr(loaded[first], field_name) & getattr(loaded[second], field_name)
            )
            if overlap_count:
                value_name = "ticket IDs" if field_name == "ticket_ids" else "ticket texts"
                raise ValueError(
                    f"{first} and {second} splits share {overlap_count} {value_name}"
                )

    return ClassificationSplits(
        train=loaded["train"].data,
        validation=loaded["validation"].data,
        test=loaded["test"].data,
    )
