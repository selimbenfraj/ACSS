"""Deterministic, metadata-preserving classification dataset splitting."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, time
from fractions import Fraction
import hashlib
import json
import math
import numbers
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Literal
from decimal import Decimal
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ai_engine.classification.data import (
    CLASSIFICATION_SPLIT_MANIFEST_VERSION,
    EXPECTED_LABELS,
    TextClassificationSplit,
    _manifest_integrity_sha256,
    read_classification_csv,
    write_classification_csv,
)
from ai_engine.classification.provenance import (
    CodeProvenance,
    classification_dataset_fingerprint,
    collect_code_provenance,
)

REQUIRED_DATA_COLUMNS = frozenset({"ticket_text", "type"})
SPLIT_NAMES = ("train", "validation", "test")
MANIFEST_SCHEMA_VERSION = CLASSIFICATION_SPLIT_MANIFEST_VERSION
_LANGUAGE_CODE = re.compile(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*")
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


class _InfeasibleStratification(ValueError):
    """Requested class coverage cannot fit the exact partition capacities."""


@dataclass(frozen=True)
class SplitConfig:
    """Split ratios and explicit policies for data quality and reporting."""

    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    stratify_by: Literal["type", "none"] = "type"
    duplicate_policy: Literal["reject", "remove", "report"] = "reject"
    on_stratification_failure: Literal["error", "unstratified"] = "error"
    allowed_languages: tuple[str, ...] | None = None
    minimum_metadata_count: int = 5

    def __post_init__(self) -> None:
        ratios = (self.train_ratio, self.validation_ratio, self.test_ratio)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            for value in ratios
        ):
            raise ValueError("split ratios must be finite positive numbers")
        if not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("split ratios must sum to 1.0")
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int):
            raise ValueError("random_seed must be an integer")
        if self.random_seed < 0:
            raise ValueError("random_seed must be non-negative")
        if self.stratify_by not in {"type", "none"}:
            raise ValueError("stratify_by must be 'type' or 'none'")
        if self.duplicate_policy not in {"reject", "remove", "report"}:
            raise ValueError("duplicate_policy must be reject, remove, or report")
        if self.on_stratification_failure not in {"error", "unstratified"}:
            raise ValueError("on_stratification_failure must be error or unstratified")
        if (
            isinstance(self.minimum_metadata_count, bool)
            or not isinstance(self.minimum_metadata_count, int)
            or self.minimum_metadata_count < 1
        ):
            raise ValueError("minimum_metadata_count must be a positive integer")
        if self.allowed_languages is not None:
            normalized = tuple(sorted({_normalize_language(value) for value in self.allowed_languages}))
            if not normalized:
                raise ValueError("allowed_languages must not be empty when provided")
            object.__setattr__(self, "allowed_languages", normalized)


@dataclass(frozen=True)
class SplitValidationReport:
    """Aggregate validation results; never includes ticket values or IDs."""

    row_counts: dict[str, int]
    class_distributions: dict[str, dict[str, int]]
    language_distributions: dict[str, dict[str, int]] | None
    duplicate_text_counts: dict[str, int]
    conflicting_duplicate_text_count: int
    id_overlap_counts: dict[str, int]
    text_overlap_counts: dict[str, int]


@dataclass(frozen=True)
class SplitGenerationResult:
    splits: dict[str, pd.DataFrame]
    manifest: dict[str, object]
    validation: SplitValidationReport
    integrity_fingerprint: str


def _canonical_value(value: object) -> dict[str, object]:
    """Return a typed, codepoint-exact JSON representation of a scalar."""
    if not pd.api.types.is_scalar(value):
        raise ValueError("dataset values must be scalar")
    if pd.isna(value):
        return {"type": "null", "value": None}
    if isinstance(value, np.bool_):
        return {"type": "numpy.bool_", "value": bool(value)}
    if isinstance(value, bool):
        return {"type": "bool", "value": value}
    if isinstance(value, str):
        return {"type": "str", "value": value}
    if isinstance(value, np.integer):
        return {"type": str(value.dtype), "value": str(int(value))}
    if isinstance(value, numbers.Integral):
        return {"type": "int", "value": str(int(value))}
    if isinstance(value, Decimal):
        return {"type": "decimal", "value": str(value.as_tuple())}
    if isinstance(value, np.floating):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite numeric dataset values are not supported")
        return {"type": str(value.dtype), "value": number.hex()}
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite numeric dataset values are not supported")
        return {"type": "float", "value": number.hex()}
    if isinstance(value, datetime):
        return {"type": "datetime", "value": value.isoformat()}
    if isinstance(value, np.datetime64):
        return {"type": "datetime", "value": pd.Timestamp(value).isoformat()}
    if isinstance(value, date):
        return {"type": "date", "value": value.isoformat()}
    if isinstance(value, time):
        return {"type": "time", "value": value.isoformat()}
    raise ValueError("unsupported dataset scalar type")


def _canonical_row_key(values: tuple[object, ...]) -> str:
    return json.dumps(
        [_canonical_value(value) for value in values],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _canonical_rows(frame: pd.DataFrame) -> list[list[dict[str, object]]]:
    columns = sorted(frame.columns)
    rows = [
        [_canonical_value(value) for value in row]
        for row in frame.loc[:, columns].itertuples(index=False, name=None)
    ]
    return sorted(
        rows,
        key=lambda row: json.dumps(
            row, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ),
    )


def _canonicalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    columns = sorted(frame.columns)
    keys = frame.loc[:, columns].apply(
        lambda row: _canonical_row_key(tuple(row)), axis=1
    )
    return frame.loc[keys.sort_values(kind="mergesort").index].reset_index(drop=True)


def _frame_digest(frame: pd.DataFrame) -> str:
    payload = {
        "schema": "acss-typed-frame-sha256-v1",
        "columns": sorted(frame.columns),
        "rows": _canonical_rows(frame),
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _normalize_language(value: str) -> str:
    if not isinstance(value, str) or not _LANGUAGE_CODE.fullmatch(value):
        raise ValueError("language value does not match the configured language-code format")
    return value.casefold()


def _validate_language_metadata(
    frame: pd.DataFrame, allowed_languages: tuple[str, ...] | None
) -> pd.DataFrame:
    if "language" not in frame.columns:
        return frame
    data = frame.copy()
    allowed = set(allowed_languages) if allowed_languages is not None else None
    normalized: list[object] = []
    malformed_count = 0
    unknown_count = 0
    for value in data["language"]:
        if pd.isna(value):
            normalized.append(pd.NA)
            continue
        try:
            code = _normalize_language(value)
        except ValueError:
            malformed_count += 1
            normalized.append(pd.NA)
            continue
        if allowed is not None and code not in allowed:
            unknown_count += 1
            normalized.append(pd.NA)
            continue
        normalized.append(code)
    if malformed_count:
        raise ValueError(f"language column contains {malformed_count} malformed values")
    if unknown_count:
        raise ValueError(
            f"language column contains {unknown_count} values outside the configured allowlist"
        )
    data["language"] = pd.array(normalized, dtype="string")
    return data


def validate_classification_frame(
    frame: pd.DataFrame,
    *,
    expected_labels: frozenset[str] | set[str] | None = EXPECTED_LABELS,
    require_ticket_id: bool = False,
) -> pd.DataFrame:
    """Validate a classification DataFrame while retaining every metadata column."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("dataset must be a pandas DataFrame")
    if frame.empty:
        raise ValueError("dataset must not be empty")
    if not frame.columns.is_unique:
        raise ValueError("dataset column names must be unique")
    if any(not isinstance(column, str) for column in frame.columns):
        raise ValueError("dataset column names must be strings")
    required = REQUIRED_DATA_COLUMNS | ({"ticket_id"} if require_ticket_id else set())
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("dataset is missing required columns: " + ", ".join(sorted(missing)))

    data = frame.copy()
    for column in ("ticket_text", "type"):
        if data[column].isna().any():
            raise ValueError(f"dataset contains missing values in {column}")
        if not data[column].map(lambda value: isinstance(value, str)).all():
            raise ValueError(f"dataset values in {column} must be strings")
        if data[column].str.strip().eq("").any():
            raise ValueError(f"dataset contains blank values in {column}")
    labels = set(data["type"])
    if expected_labels is not None:
        if labels != set(expected_labels):
            raise ValueError("dataset labels do not match the configured label set")

    if "ticket_id" in data.columns:
        if data["ticket_id"].isna().any():
            raise ValueError("dataset contains missing values in ticket_id")
        if not data["ticket_id"].map(lambda value: isinstance(value, str)).all():
            raise ValueError("ticket_id values must be strings")
        if data["ticket_id"].eq("").any() or data["ticket_id"].str.strip().eq("").any():
            raise ValueError("dataset contains empty ticket_id values")
        if data["ticket_id"].ne(data["ticket_id"].str.strip()).any():
            raise ValueError("ticket_id values must not have surrounding whitespace")
        if data["ticket_id"].duplicated().any():
            raise ValueError("dataset contains duplicate ticket_id values")

    for column in data.columns:
        if column in {"ticket_text", "type", "ticket_id"}:
            continue
        values = data[column].dropna()
        if not values.map(lambda value: isinstance(value, str)).all():
            raise ValueError(f"metadata values in {column} must be strings or missing")
    if require_ticket_id and "ticket_id" not in data:
        raise ValueError("ticket_id is required for classification service splits")
    return data.reset_index(drop=True)


def _duplicate_text_count(frame: pd.DataFrame) -> int:
    return int(frame["ticket_text"].duplicated(keep="first").sum())


def _conflicting_duplicate_text_count(frame: pd.DataFrame) -> int:
    return int(
        frame.groupby("ticket_text", sort=False)["type"].nunique().gt(1).sum()
    )


def _allocate_counts(
    size: int, ratios: tuple[float, float, float]
) -> tuple[int, int, int]:
    if size < 3:
        raise ValueError("at least three rows are required for non-empty partitions")
    exact_ratios = [Fraction(str(ratio)) for ratio in ratios]
    ratio_total = sum(exact_ratios)
    raw = [Fraction(size) * ratio / ratio_total for ratio in exact_ratios]
    counts = [value.numerator // value.denominator for value in raw]
    remaining = size - sum(counts)
    for index in sorted(
        range(3), key=lambda i: (-(raw[i] - counts[i]), i)
    )[:remaining]:
        counts[index] += 1
    if any(count < 1 for count in counts):
        raise ValueError("split ratios produce an empty partition for this dataset size")
    return counts[0], counts[1], counts[2]


@dataclass
class _FlowEdge:
    to: int
    reverse: int
    capacity: int
    cost: Fraction
    initial_capacity: int


def _add_flow_edge(
    graph: list[list[_FlowEdge]], source: int, destination: int,
    capacity: int, cost: Fraction = Fraction(0),
) -> _FlowEdge:
    forward = _FlowEdge(
        destination, len(graph[destination]), capacity, cost, capacity
    )
    reverse = _FlowEdge(source, len(graph[source]), 0, -cost, 0)
    graph[source].append(forward)
    graph[destination].append(reverse)
    return forward


def _absolute_deviation_segments(
    lower: int, upper: int, quota: Fraction
) -> list[tuple[int, Fraction]]:
    """Compress the convex integer L1 cost into at most three constant-cost arcs."""
    remaining = upper - lower
    if remaining <= 0:
        return []
    segments: list[tuple[int, Fraction]] = []
    cursor = lower
    floor_quota = quota.numerator // quota.denominator
    if cursor < floor_quota:
        capacity = min(remaining, floor_quota - cursor)
        segments.append((capacity, Fraction(-1)))
        cursor += capacity
        remaining -= capacity
    if remaining and quota.denominator != 1 and cursor == floor_quota:
        fractional_part = quota - floor_quota
        segments.append((1, 1 - 2 * fractional_part))
        cursor += 1
        remaining -= 1
    if remaining:
        segments.append((remaining, Fraction(1)))
    return segments


def _class_aware_allocation(
    labels: pd.Series,
    ratios: tuple[float, float, float],
    target_counts: tuple[int, int, int],
) -> dict[str, list[int]]:
    """Solve the exact three-way allocation as deterministic min-cost flow.

    Classes with at least three samples have a lower bound of one in each split.
    Classes with two samples have a capacity of one per split, so their two rows
    occupy distinct splits; singleton classes occupy one split. A min-cost flow
    satisfies all class and split totals globally, minimizing total absolute
    deviation from class ratio quotas. The graph has O(C) nodes and arcs (C is
    the number of labels); successive shortest augmenting paths have worst-case
    O(N * V * E) time and O(C) memory, with capacities carried in bulk. Stable
    class/split/edge ordering makes equal-cost choices deterministic.
    """
    class_counts = {str(label): int(count) for label, count in labels.value_counts().items()}
    ordered_labels = sorted(class_counts)
    lower = {
        label: ([1, 1, 1] if count >= 3 else [0, 0, 0])
        for label, count in class_counts.items()
    }
    upper = {
        label: ([count - 2] * 3 if count >= 3 else [1] * 3)
        for label, count in class_counts.items()
    }
    lower_totals = [sum(lower[label][split] for label in ordered_labels) for split in range(3)]
    residual_targets = [target_counts[split] - lower_totals[split] for split in range(3)]
    if any(value < 0 for value in residual_targets):
        raise _InfeasibleStratification(
            "target split size is below the required minimum class representation"
        )

    source = 0
    class_start = 1
    split_start = class_start + len(ordered_labels)
    sink = split_start + 3
    graph: list[list[_FlowEdge]] = [[] for _ in range(sink + 1)]
    edge_refs: dict[str, list[tuple[int, _FlowEdge]]] = {}
    total_flow = 0
    for class_index, label in enumerate(ordered_labels):
        class_node = class_start + class_index
        supply = class_counts[label] - sum(lower[label])
        total_flow += supply
        _add_flow_edge(graph, source, class_node, supply)
        edge_refs[label] = []
        for split_index in range(3):
            if upper[label][split_index] < lower[label][split_index]:
                raise RuntimeError("invalid class allocation bounds")
            quota = Fraction(str(ratios[split_index])) * class_counts[label]
            for segment_capacity, cost in _absolute_deviation_segments(
                lower[label][split_index], upper[label][split_index], quota
            ):
                edge = _add_flow_edge(
                    graph, class_node, split_start + split_index,
                    segment_capacity, cost,
                )
                edge_refs[label].append((split_index, edge))
    if sum(residual_targets) != total_flow:
        raise _InfeasibleStratification(
            "class representation bounds do not match requested split totals"
        )
    for split_index, capacity in enumerate(residual_targets):
        _add_flow_edge(graph, split_start + split_index, sink, capacity)

    sent = 0
    node_count = len(graph)
    while sent < total_flow:
        distances: list[Fraction | None] = [None] * node_count
        parents: list[tuple[int, int] | None] = [None] * node_count
        distances[source] = Fraction(0)
        for _ in range(node_count - 1):
            changed = False
            for node, edges in enumerate(graph):
                if distances[node] is None:
                    continue
                for edge_index, edge in enumerate(edges):
                    if edge.capacity <= 0:
                        continue
                    candidate = distances[node] + edge.cost
                    if distances[edge.to] is None or candidate < distances[edge.to]:
                        distances[edge.to] = candidate
                        parents[edge.to] = (node, edge_index)
                        changed = True
            if not changed:
                break
        if parents[sink] is None:
            raise _InfeasibleStratification(
                "no allocation satisfies exact split totals and class representation"
            )

        amount = total_flow - sent
        node = sink
        path_length = 0
        while node != source:
            parent = parents[node]
            if parent is None or path_length >= node_count:
                raise RuntimeError("allocation flow produced an invalid augmenting path")
            previous, edge_index = parent
            amount = min(amount, graph[previous][edge_index].capacity)
            node = previous
            path_length += 1
        node = sink
        while node != source:
            previous, edge_index = parents[node]  # type: ignore[misc]
            edge = graph[previous][edge_index]
            edge.capacity -= amount
            graph[node][edge.reverse].capacity += amount
            node = previous
        sent += amount

    allocation = {label: list(lower[label]) for label in ordered_labels}
    for label in ordered_labels:
        for split_index, edge in edge_refs[label]:
            allocation[label][split_index] += edge.initial_capacity - edge.capacity

    if any(sum(allocation[label]) != class_counts[label] for label in ordered_labels):
        raise RuntimeError("class-aware flow did not preserve per-class totals")
    if tuple(sum(allocation[label][split] for label in ordered_labels) for split in range(3)) != target_counts:
        raise RuntimeError("class-aware flow did not preserve exact split totals")
    return allocation


def _partition_indices(
    frame: pd.DataFrame,
    config: SplitConfig,
    target_counts: tuple[int, int, int],
) -> tuple[dict[str, list[int]], str]:
    names = {0: "train", 1: "validation", 2: "test"}
    rng = np.random.default_rng(config.random_seed)
    if config.stratify_by == "type":
        assignments = _class_aware_allocation(
            frame["type"],
            (config.train_ratio, config.validation_ratio, config.test_ratio),
            target_counts,
        )
        result = {name: [] for name in names.values()}
        for label in sorted(assignments):
            indices = np.flatnonzero(frame["type"].to_numpy() == label)
            indices = rng.permutation(indices)
            cursor = 0
            for split_index, count in enumerate(assignments[label]):
                result[names[split_index]].extend(
                    int(index) for index in indices[cursor:cursor + count]
                )
                cursor += count
        for name in result:
            result[name].sort()
        flattened = result["train"] + result["validation"] + result["test"]
        if len(flattened) != len(frame) or set(flattened) != set(range(len(frame))):
            raise RuntimeError("class-aware allocation did not assign every row exactly once")
        for label, count in frame["type"].value_counts().items():
            presence = sum(
                frame.iloc[result[name]]["type"].eq(label).any()
                for name in names.values()
            )
            if presence != min(int(count), 3):
                raise _InfeasibleStratification(
                    "class allocation did not preserve feasible class representation"
                )
        return result, "type_class_aware_min_cost_flow_l1"

    indices = np.arange(len(frame))
    train, remainder = train_test_split(
        indices,
        train_size=target_counts[0],
        random_state=config.random_seed,
        stratify=None,
    )
    validation, test = train_test_split(
        remainder,
        train_size=target_counts[1],
        random_state=config.random_seed,
        stratify=None,
    )
    result = {
        "train": sorted(int(index) for index in train),
        "validation": sorted(int(index) for index in validation),
        "test": sorted(int(index) for index in test),
    }
    flattened = result["train"] + result["validation"] + result["test"]
    if len(flattened) != len(frame) or set(flattened) != set(range(len(frame))):
        raise RuntimeError("split allocation did not assign every row exactly once")
    return result, "none"


def _distribution(frame: pd.DataFrame, column: str) -> dict[str, int]:
    values = ["<missing>" if pd.isna(value) else str(value) for value in frame[column]]
    return {key: int(value) for key, value in sorted(Counter(values).items())}


def _suppress_small_counts(
    distribution: dict[str, int], minimum_count: int
) -> dict[str, int]:
    visible = {key: count for key, count in distribution.items() if count >= minimum_count}
    suppressed = sum(count for count in distribution.values() if count < minimum_count)
    if suppressed:
        visible["<suppressed>"] = suppressed
    return dict(sorted(visible.items()))


def validate_splits(
    splits: dict[str, pd.DataFrame], *, reject_overlap: bool = True
) -> SplitValidationReport:
    """Check split schemas, IDs and text boundaries, returning aggregate counts."""
    if set(splits) != set(SPLIT_NAMES):
        raise ValueError("splits must contain exactly train, validation, and test")
    if any(not isinstance(splits[name], pd.DataFrame) or splits[name].empty for name in SPLIT_NAMES):
        raise ValueError("all splits must be non-empty dataframes")
    normalized: dict[str, pd.DataFrame] = {}
    expected_columns: set[str] | None = None
    for name in SPLIT_NAMES:
        current = validate_classification_frame(
            splits[name], expected_labels=None, require_ticket_id=True
        )
        columns = set(current.columns)
        if expected_columns is None:
            expected_columns = columns
        elif columns != expected_columns:
            raise ValueError("split column schemas do not match")
        normalized[name] = current
    splits = normalized
    id_overlaps: dict[str, int] = {}
    text_overlaps: dict[str, int] = {}
    for left_index, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[left_index + 1:]:
            key = f"{left}:{right}"
            id_overlaps[key] = len(
                set(splits[left]["ticket_id"]) & set(splits[right]["ticket_id"])
            )
            text_overlaps[key] = len(
                set(splits[left]["ticket_text"]) & set(splits[right]["ticket_text"])
            )
    combined = pd.concat([splits[name] for name in SPLIT_NAMES], ignore_index=True)
    conflicting_count = _conflicting_duplicate_text_count(combined)
    if conflicting_count:
        raise ValueError(
            f"split validation found {conflicting_count} exact text groups with conflicting labels"
        )
    if reject_overlap and any(id_overlaps.values()):
        raise ValueError("split validation found ticket_id overlap between partitions")
    if reject_overlap and any(text_overlaps.values()):
        raise ValueError("split validation found exact ticket_text overlap between partitions")
    has_language = all("language" in splits[name].columns for name in SPLIT_NAMES)
    duplicate_counts = {name: _duplicate_text_count(splits[name]) for name in SPLIT_NAMES}
    return SplitValidationReport(
        row_counts={name: len(splits[name]) for name in SPLIT_NAMES},
        class_distributions={name: _distribution(splits[name], "type") for name in SPLIT_NAMES},
        language_distributions=(
            {name: _distribution(splits[name], "language") for name in SPLIT_NAMES}
            if has_language else None
        ),
        duplicate_text_counts=duplicate_counts,
        conflicting_duplicate_text_count=conflicting_count,
        id_overlap_counts=id_overlaps,
        text_overlap_counts=text_overlaps,
    )


def _validate_manifest_identifier(name: str, value: str | None) -> None:
    if value is None:
        return
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError(f"{name} must be a non-empty identifier of at most 128 characters")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", value):
        raise ValueError(f"{name} must be a non-sensitive identifier token")


def _manifest_split_fingerprint(
    splits: dict[str, pd.DataFrame], *, provenance: str, version: str
) -> str:
    base_splits = {}
    for name in SPLIT_NAMES:
        pairs = sorted(zip(splits[name]["ticket_text"], splits[name]["type"]))
        base_splits[name] = TextClassificationSplit(
            tuple(text for text, _ in pairs),
            tuple(label for _, label in pairs),
        )
    base = classification_dataset_fingerprint(
        base_splits, dataset_provenance=provenance, dataset_version=version
    )
    metadata = _frame_digest(
        pd.concat([splits[name] for name in SPLIT_NAMES], ignore_index=True)
    )
    return "sha256:" + hashlib.sha256(f"{base}\0{metadata}".encode("utf-8")).hexdigest()


def _train_only_fingerprint(
    train: pd.DataFrame, *, provenance: str, version: str
) -> str:
    pairs = sorted(zip(train["ticket_text"], train["type"]))
    training_split = TextClassificationSplit(
        tuple(text for text, _ in pairs), tuple(label for _, label in pairs)
    )
    return classification_dataset_fingerprint(
        {"train": training_split},
        dataset_provenance=provenance,
        dataset_version=version,
    )


def _generation_integrity_fingerprint(
    splits: dict[str, pd.DataFrame], manifest: dict[str, object]
) -> str:
    payload = {
        "manifest": manifest,
        "splits": {name: _frame_digest(splits[name]) for name in SPLIT_NAMES},
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def generate_classification_splits(
    frame: pd.DataFrame,
    *,
    config: SplitConfig | None = None,
    dataset_name: str = "classification-dataset",
    dataset_source: str | None = None,
    dataset_version: str | None = None,
    code_provenance: CodeProvenance | None = None,
    generated_at: datetime | None = None,
) -> SplitGenerationResult:
    """Validate, split, fingerprint and describe a classification DataFrame."""
    effective = config or SplitConfig()
    _validate_manifest_identifier("dataset_name", dataset_name)
    _validate_manifest_identifier("dataset_source", dataset_source)
    _validate_manifest_identifier("dataset_version", dataset_version)
    data = validate_classification_frame(frame, require_ticket_id=True)
    data = _validate_language_metadata(data, effective.allowed_languages)
    data = _canonicalize_frame(data)
    input_fingerprint = _frame_digest(data)
    duplicate_count = _duplicate_text_count(data)
    conflicting_count = _conflicting_duplicate_text_count(data)
    if conflicting_count:
        raise ValueError(
            f"dataset contains {conflicting_count} exact text groups with conflicting labels"
        )
    if duplicate_count and effective.duplicate_policy == "reject":
        raise ValueError(f"dataset contains {duplicate_count} exact duplicate texts")
    if duplicate_count and effective.duplicate_policy == "remove":
        data = data.drop_duplicates(subset=["ticket_text"], keep="first").reset_index(drop=True)

    ratios = (effective.train_ratio, effective.validation_ratio, effective.test_ratio)
    target_counts = _allocate_counts(len(data), ratios)
    try:
        indices, strategy = _partition_indices(data, effective, target_counts)
    except _InfeasibleStratification:
        if effective.stratify_by != "type" or effective.on_stratification_failure != "unstratified":
            raise ValueError(
                "target stratification cannot satisfy exact split sizes and class representation"
            ) from None
        unstratified_config = SplitConfig(
            train_ratio=effective.train_ratio,
            validation_ratio=effective.validation_ratio,
            test_ratio=effective.test_ratio,
            random_seed=effective.random_seed,
            stratify_by="none",
            duplicate_policy=effective.duplicate_policy,
            on_stratification_failure=effective.on_stratification_failure,
            allowed_languages=effective.allowed_languages,
            minimum_metadata_count=effective.minimum_metadata_count,
        )
        indices, _ = _partition_indices(data, unstratified_config, target_counts)
        strategy = "none_explicit_fallback_after_infeasible_class_aware_allocation"

    splits = {
        name: data.iloc[indices[name]].copy().reset_index(drop=True)
        for name in SPLIT_NAMES
    }
    validation = validate_splits(
        splits, reject_overlap=effective.duplicate_policy != "report"
    )
    if effective.duplicate_policy == "report" and any(validation.text_overlap_counts.values()):
        raise ValueError("report-only duplicate policy produced cross-split text overlap")
    if validation.conflicting_duplicate_text_count:
        raise ValueError(
            "generated splits contain exact text groups with conflicting labels"
        )

    provenance = dataset_source or dataset_name
    version = dataset_version or "unspecified"
    split_fingerprint = _manifest_split_fingerprint(
        splits, provenance=provenance, version=version
    )
    training_fingerprint = _train_only_fingerprint(
        splits["train"], provenance=provenance, version=version
    )
    code = code_provenance or collect_code_provenance(_REPOSITORY_ROOT)
    timestamp = generated_at or datetime.now(UTC)
    if timestamp.tzinfo is None:
        raise ValueError("generated_at must be timezone-aware")

    public_classes = {
        name: _suppress_small_counts(dist, effective.minimum_metadata_count)
        for name, dist in validation.class_distributions.items()
    }
    public_languages = (
        {
            name: _suppress_small_counts(dist, effective.minimum_metadata_count)
            for name, dist in validation.language_distributions.items()
        }
        if validation.language_distributions is not None else None
    )
    manifest_config = asdict(effective)
    manifest_config.pop("allowed_languages")
    manifest_config["language_allowlist_policy"] = (
        "configured" if effective.allowed_languages is not None else "syntax_only"
    )
    manifest: dict[str, object] = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "split_names": list(SPLIT_NAMES),
        "split_columns": sorted(data.columns),
        "dataset_name": dataset_name,
        "dataset_source": dataset_source,
        "dataset_version": dataset_version,
        "input_dataset_fingerprint": input_fingerprint,
        "training_data_fingerprint": training_fingerprint,
        "split_fingerprint": split_fingerprint,
        "fingerprint_algorithm": "sha256; typed canonical JSON; codepoint-exact Unicode",
        "split_configuration": {
            **manifest_config,
            "actual_stratification": strategy,
        },
        "duplicate_text_count": duplicate_count,
        "conflicting_duplicate_text_count": conflicting_count,
        "row_counts": validation.row_counts,
        "class_distributions": public_classes,
        "language_distributions": public_languages,
        "minimum_metadata_count": effective.minimum_metadata_count,
        "generation_timestamp_utc": timestamp.astimezone(UTC).isoformat(),
        "runtime": {
            "python_version": __import__("platform").python_version(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "scikit_learn_version": __import__("sklearn").__version__,
        },
        "code_provenance": {
            "code_version": code.code_version,
            "code_state": code.code_state,
            "working_tree_fingerprint": code.working_tree_fingerprint,
            "fingerprint_complete": code.fingerprint_complete,
            "fingerprint_scope": code.fingerprint_scope,
            "fingerprint_status": code.fingerprint_status,
            "untracked_source_files_included": code.untracked_source_files_included,
        },
    }
    return SplitGenerationResult(
        splits=splits,
        manifest=manifest,
        validation=validation,
        integrity_fingerprint=_generation_integrity_fingerprint(splits, manifest),
    )


def validate_output_target(
    output_dir: str | Path,
    *,
    input_path: str | Path | None = None,
    allow_repository_output: bool = False,
) -> Path:
    """Preflight output paths; existing destinations are never overwritten."""
    destination = Path(output_dir).expanduser().resolve()
    if input_path is not None:
        source = Path(input_path).expanduser().resolve()
        artifact_paths = {destination / f"{name}.csv" for name in SPLIT_NAMES}
        artifact_paths.add(destination / "manifest.json")
        if source == destination or source.is_relative_to(destination) or source in artifact_paths:
            raise ValueError("output path would contain or overwrite the input dataset")
    if not allow_repository_output and destination.is_relative_to(_REPOSITORY_ROOT):
        raise ValueError("refusing to write dataset files inside the repository")
    if destination.exists():
        raise FileExistsError("output directory already exists; overwrite is not supported")
    return destination


def _write_manifest(path: Path, manifest: dict[str, object]) -> None:
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _normalized_csv_frame(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    for column in normalized.columns:
        normalized[column] = normalized[column].map(
            lambda value: pd.NA if pd.isna(value) else str(value)
        ).astype("string")
    return normalized


def _cleanup_publication_directory(path: Path, description: str) -> None:
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        return
    except OSError:
        warnings.warn(
            f"best-effort cleanup failed for the {description}; inspect the output directory manually",
            RuntimeWarning,
            stacklevel=2,
        )


def write_split_generation(
    result: SplitGenerationResult,
    output_dir: str | Path,
    *,
    input_path: str | Path | None = None,
    allow_repository_output: bool = False,
) -> Path:
    """Stage, validate, then publish a complete output directory without overwrite.

    The final directory is reserved without replacing an existing path. CSVs are
    moved individually and ``manifest.json`` is moved last as the validity
    marker. This is not an atomic directory publication. On an exception or
    interruption, cleanup is attempted; if cleanup fails, the strict loader
    rejects the unmarked partial directory.
    """
    destination = validate_output_target(
        output_dir,
        input_path=input_path,
        allow_repository_output=allow_repository_output,
    )
    try:
        source_manifest = json.loads(json.dumps(result.manifest))
    except (TypeError, ValueError):
        raise ValueError("split generation manifest is not valid JSON metadata") from None
    if result.integrity_fingerprint != _generation_integrity_fingerprint(
        result.splits, source_manifest
    ):
        raise ValueError("split generation result changed after generation")
    validate_splits(result.splits)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent))
    reserved = False
    try:
        for name in SPLIT_NAMES:
            write_classification_csv(result.splits[name], staging / f"{name}.csv")
        staged_splits = {
            name: read_classification_csv(staging / f"{name}.csv")
            for name in SPLIT_NAMES
        }
        validate_splits(staged_splits)
        for name in SPLIT_NAMES:
            expected = _normalized_csv_frame(result.splits[name])
            actual = _normalized_csv_frame(staged_splits[name])
            pd.testing.assert_frame_equal(expected, actual, check_dtype=True)
        if {
            name: len(staged_splits[name]) for name in SPLIT_NAMES
        } != source_manifest.get("row_counts"):
            raise ValueError("staged split row counts do not match the manifest")

        staged_integrity = _generation_integrity_fingerprint(
            staged_splits, source_manifest
        )
        if staged_integrity != result.integrity_fingerprint:
            raise ValueError("serialized split content differs from its generated result")

        publication_manifest = json.loads(json.dumps(source_manifest))
        provenance = publication_manifest.get("dataset_source") or publication_manifest["dataset_name"]
        version = publication_manifest.get("dataset_version") or "unspecified"
        publication_manifest["split_fingerprint"] = _manifest_split_fingerprint(
            staged_splits, provenance=provenance, version=version
        )
        publication_manifest["training_data_fingerprint"] = _train_only_fingerprint(
            staged_splits["train"], provenance=provenance, version=version
        )
        publication_manifest["row_counts"] = {
            name: len(staged_splits[name]) for name in SPLIT_NAMES
        }
        publication_manifest["split_columns"] = sorted(staged_splits["train"].columns)
        minimum_count = int(publication_manifest["minimum_metadata_count"])
        validation = validate_splits(staged_splits)
        publication_manifest["class_distributions"] = {
            name: _suppress_small_counts(distribution, minimum_count)
            for name, distribution in validation.class_distributions.items()
        }
        publication_manifest["language_distributions"] = (
            {
                name: _suppress_small_counts(distribution, minimum_count)
                for name, distribution in validation.language_distributions.items()
            }
            if validation.language_distributions is not None else None
        )
        publication_manifest["split_csv_sha256"] = {
            f"{name}.csv": f"sha256:{hashlib.sha256((staging / f'{name}.csv').read_bytes()).hexdigest()}"
            for name in SPLIT_NAMES
        }
        publication_manifest["manifest_integrity_sha256"] = _manifest_integrity_sha256(
            publication_manifest
        )

        staged_manifest = staging / "manifest.json"
        _write_manifest(staged_manifest, publication_manifest)
        loaded_manifest = json.loads(staged_manifest.read_text(encoding="utf-8"))
        if loaded_manifest != publication_manifest:
            raise ValueError("staged manifest validation failed")

        # mkdir is the no-overwrite reservation. The manifest remains the validity marker.
        destination.mkdir()
        reserved = True
        for name in SPLIT_NAMES:
            os.rename(staging / f"{name}.csv", destination / f"{name}.csv")
        os.rename(staged_manifest, destination / "manifest.json")
        return destination / "manifest.json"
    except BaseException:
        if reserved:
            _cleanup_publication_directory(destination, "incomplete split publication")
        raise
    finally:
        _cleanup_publication_directory(staging, "split staging directory")
