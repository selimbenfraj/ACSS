from __future__ import annotations

from datetime import UTC, datetime
import itertools
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

import ai_engine.classification.splitting as splitting
from ai_engine.classification.data import (
    CSV_ESCAPE_PREFIX,
    CSV_NULL_TOKEN,
    TextClassificationSplit,
    _manifest_integrity_sha256,
    load_classification_splits,
    load_generated_classification_splits,
    read_classification_csv,
    write_classification_csv,
)
from ai_engine.classification.provenance import (
    CodeProvenance,
    classification_dataset_fingerprint,
)
from ai_engine.classification.splitting import (
    SplitConfig,
    _InfeasibleStratification,
    _allocate_counts,
    _canonical_value,
    _class_aware_allocation,
    _frame_digest,
    generate_classification_splits,
    validate_classification_frame,
    validate_output_target,
    validate_splits,
    write_split_generation,
)

LABELS = ("Change", "Incident", "Problem", "Request")
FIXED_TIME = datetime(2026, 1, 2, tzinfo=UTC)
CODE = CodeProvenance(
    code_version="git:synthetic",
    code_state="clean",
    working_tree_fingerprint="sha256:" + "a" * 64,
    fingerprint_complete=True,
    fingerprint_scope="test",
    untracked_source_files_included=0,
    fingerprint_status="complete",
)


def _frame(rows_per_label: int = 20) -> pd.DataFrame:
    rows = []
    for label_index, label in enumerate(LABELS):
        for index in range(rows_per_label):
            rows.append({
                "ticket_id": f"synthetic-{label_index}-{index}",
                "ticket_text": f"artificial {label.lower()} phrase {index}",
                "type": label,
                "language": ("en", "fr", "ar")[index % 3],
                "queue": f"queue-{label_index % 2}",
            })
    return pd.DataFrame(rows)


def _generate(frame: pd.DataFrame, **config_kwargs):
    generated_at = config_kwargs.pop("generated_at", FIXED_TIME)
    return generate_classification_splits(
        frame,
        config=SplitConfig(**config_kwargs),
        dataset_name="synthetic-fixture",
        dataset_source="unit-test",
        dataset_version="v1",
        code_provenance=CODE,
        generated_at=generated_at,
    )


def test_same_seed_and_row_order_produce_identical_membership_and_manifest():
    frame = _frame()
    first = _generate(frame)
    second = _generate(frame.sample(frac=1, random_state=99))
    for name in ("train", "validation", "test"):
        pd.testing.assert_frame_equal(first.splits[name], second.splits[name])
    assert first.manifest == second.manifest


def test_different_seeds_change_membership_and_ratios_keep_exact_counts():
    frame = _frame()
    first = _generate(frame, random_seed=7, train_ratio=0.5, validation_ratio=0.25, test_ratio=0.25)
    second = _generate(frame, random_seed=8, train_ratio=0.5, validation_ratio=0.25, test_ratio=0.25)
    assert first.validation.row_counts == {"train": 40, "validation": 20, "test": 20}
    assert first.manifest["split_fingerprint"] != second.manifest["split_fingerprint"]


def test_class_aware_allocation_handles_rare_classes_and_preserves_exact_totals():
    counts = {"Incident": 4, "Request": 32, "Problem": 32, "Change": 32}
    rows = []
    for label, count in counts.items():
        for index in range(count):
            rows.append({
                "ticket_id": f"id-{label}-{index}",
                "ticket_text": f"text-{label}-{index}",
                "type": label,
            })
    result = _generate(pd.DataFrame(rows))
    assert result.validation.row_counts == {"train": 70, "validation": 15, "test": 15}
    rare_counts = {
        name: int(result.splits[name]["type"].eq("Incident").sum())
        for name in ("train", "validation", "test")
    }
    assert rare_counts == {"train": 2, "validation": 1, "test": 1}
    assert sum(result.validation.row_counts.values()) == len(rows)


def test_largest_remainder_normalizes_near_unit_ratios_for_extreme_row_counts():
    counts = splitting._allocate_counts(
        1_000_000_000_000, (0.5, 0.25, 0.2500000004)
    )
    assert sum(counts) == 1_000_000_000_000
    assert counts == (499_999_999_800, 249_999_999_900, 250_000_000_300)


@pytest.mark.parametrize(
    ("minority_count", "expected_presence"),
    [(3, 3), (2, 2), (1, 1)],
)
def test_counts_three_two_and_one_are_allocated_without_duplicating_samples(
    minority_count, expected_presence
):
    counts = {"Incident": minority_count, "Request": 30, "Problem": 30, "Change": 30}
    frame = pd.DataFrame([
        {"ticket_id": f"id-{label}-{index}", "ticket_text": f"text-{label}-{index}", "type": label}
        for label, count in counts.items()
        for index in range(count)
    ])
    result = _generate(frame)
    present = sum(
        result.splits[name]["type"].eq("Incident").any()
        for name in ("train", "validation", "test")
    )
    assert present == expected_presence
    assert sum(result.validation.row_counts.values()) == len(frame)


def test_multiple_minority_classes_are_represented_when_feasible():
    counts = {"Incident": 4, "Request": 3, "Problem": 20, "Change": 73}
    frame = pd.DataFrame([
        {"ticket_id": f"id-{label}-{index}", "ticket_text": f"text-{label}-{index}", "type": label}
        for label, count in counts.items()
        for index in range(count)
    ])
    result = _generate(frame)
    for label, count in counts.items():
        if count >= 3:
            assert all(result.splits[name]["type"].eq(label).any() for name in ("train", "validation", "test"))


def _allocation_choices(count):
    if count == 1:
        return ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    if count == 2:
        return ((1, 1, 0), (1, 0, 1), (0, 1, 1))
    return tuple(
        (train, validation, count - train - validation)
        for train in range(1, count - 1)
        for validation in range(1, count - train)
        if count - train - validation >= 1
    )


def _brute_force_allocation_feasible(class_counts, targets):
    for candidate in itertools.product(
        *(_allocation_choices(count) for count in class_counts)
    ):
        if tuple(sum(row[split] for row in candidate) for split in range(3)) == targets:
            return True
    return False


@pytest.mark.parametrize(
    ("class_counts", "ratios"),
    [
        ([2, 2, 9], (0.70, 0.15, 0.15)),
        ([1, 1, 1], (1 / 3, 1 / 3, 1 / 3)),
        ([1, 2, 3], (1 / 3, 1 / 3, 1 / 3)),
        ([2, 2, 2], (1 / 3, 1 / 3, 1 / 3)),
        ([3, 3, 3], (1 / 3, 1 / 3, 1 / 3)),
        ([4, 4, 4], (1 / 3, 1 / 3, 1 / 3)),
        ([1, 1, 10], (0.70, 0.15, 0.15)),
        ([2, 2, 10], (0.70, 0.15, 0.15)),
        ([2, 3, 9], (0.70, 0.15, 0.15)),
        ([4, 4, 9], (0.70, 0.15, 0.15)),
    ],
)
def test_global_allocator_matches_brute_force_oracle_for_required_compositions(
    class_counts, ratios
):
    targets = _allocate_counts(sum(class_counts), ratios)
    feasible = _brute_force_allocation_feasible(class_counts, targets)
    labels = pd.Series([
        str(class_index)
        for class_index, count in enumerate(class_counts)
        for _ in range(count)
    ])
    try:
        allocation = _class_aware_allocation(labels, ratios, targets)
    except _InfeasibleStratification:
        assert not feasible
    else:
        assert feasible
        assert tuple(
            sum(allocation[label][split] for label in allocation)
            for split in range(3)
        ) == targets
        for label, count in zip(sorted(allocation), class_counts):
            assert sum(allocation[label]) == count
            assert sum(value > 0 for value in allocation[label]) == min(count, 3)


def _positive_compositions(total, parts, prefix=()):
    if parts == 1:
        yield prefix + (total,)
        return
    for value in range(1, total - parts + 2):
        yield from _positive_compositions(total - value, parts - 1, prefix + (value,))


def test_global_allocator_agrees_with_oracle_for_exhaustive_small_compositions():
    ratios = (1 / 3, 1 / 3, 1 / 3)
    for total in range(3, 10):
        targets = _allocate_counts(total, ratios)
        for class_count in range(1, min(4, total) + 1):
            for counts in _positive_compositions(total, class_count):
                feasible = _brute_force_allocation_feasible(counts, targets)
                labels = pd.Series([
                    str(class_index)
                    for class_index, count in enumerate(counts)
                    for _ in range(count)
                ])
                try:
                    actual = _class_aware_allocation(labels, ratios, targets)
                except _InfeasibleStratification:
                    assert not feasible, (counts, targets)
                else:
                    assert feasible, (counts, targets)
                    assert tuple(
                        sum(actual[label][split] for label in actual)
                        for split in range(3)
                    ) == targets


def test_counterexample_uses_global_repair_and_is_deterministic():
    counts = {"A": 2, "B": 2, "C": 9}
    labels = pd.Series([label for label, count in counts.items() for _ in range(count)])
    ratios = (0.70, 0.15, 0.15)
    targets = _allocate_counts(sum(counts.values()), ratios)
    first = _class_aware_allocation(labels, ratios, targets)
    second = _class_aware_allocation(labels.sample(frac=1, random_state=7), ratios, targets)
    assert first == second
    assert targets == (9, 2, 2)
    assert tuple(sum(first[label][split] for label in first) for split in range(3)) == targets
    assert all(sum(first[label]) == count for label, count in counts.items())
    assert all(sum(value > 0 for value in first[label]) == min(count, 3) for label, count in counts.items())


def test_class_representation_infeasibility_requires_explicit_fallback():
    counts = [3, 3, 3]
    ratios = (0.70, 0.15, 0.15)
    labels = pd.Series([str(i) for i, count in enumerate(counts) for _ in range(count)])
    targets = _allocate_counts(sum(counts), ratios)
    with pytest.raises(_InfeasibleStratification):
        _class_aware_allocation(labels, ratios, targets)
    frame = _frame()
    fallback = _generate(
        frame,
        train_ratio=0.98,
        validation_ratio=0.01,
        test_ratio=0.01,
        on_stratification_failure="unstratified",
    )
    assert fallback.manifest["split_configuration"]["actual_stratification"].startswith(
        "none_explicit_fallback"
    )


def test_small_partitions_detect_infeasible_class_coverage_and_fallback_is_explicit():
    config = {
        "train_ratio": 0.98,
        "validation_ratio": 0.01,
        "test_ratio": 0.01,
    }
    with pytest.raises(ValueError, match="target stratification cannot satisfy"):
        _generate(_frame(), **config)
    fallback = _generate(
        _frame(), **config, on_stratification_failure="unstratified"
    )
    assert fallback.manifest["split_configuration"]["actual_stratification"].startswith("none_explicit_fallback")


def test_stratified_splits_report_all_classes_and_no_overlap():
    result = _generate(_frame())
    for distribution in result.validation.class_distributions.values():
        assert set(distribution) == set(LABELS)
    assert not any(result.validation.id_overlap_counts.values())
    assert not any(result.validation.text_overlap_counts.values())
    assert result.validation.row_counts == {"train": 56, "validation": 12, "test": 12}


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (pd.DataFrame(), "must not be empty"),
        (pd.DataFrame({"ticket_text": ["x"]}), "missing required columns"),
        (_frame().assign(ticket_text=lambda df: df.ticket_text.mask(df.index == 0)), "missing values"),
        (_frame().assign(type=lambda df: df.type.mask(df.index == 0)), "missing values"),
        (_frame().assign(ticket_text="  "), "blank values"),
        (_frame().assign(type="Unexpected"), "label set"),
        (_frame().assign(ticket_id="same-id"), "duplicate ticket_id"),
    ],
)
def test_schema_and_content_validation(frame, message):
    with pytest.raises((TypeError, ValueError), match=message):
        validate_classification_frame(frame)


@pytest.mark.parametrize("ticket_id", [" ID-001", "ID-001 ", "  ID-001  "])
def test_ticket_ids_with_surrounding_whitespace_are_rejected(ticket_id):
    frame = _frame()
    frame.loc[0, "ticket_id"] = ticket_id
    with pytest.raises(ValueError, match="surrounding whitespace"):
        validate_classification_frame(frame, require_ticket_id=True)


def test_ticket_id_contract_distinguishes_missing_empty_duplicate_and_unicode_ids():
    frame = _frame()
    frame.loc[0, "ticket_id"] = "ID-001"
    frame.loc[1, "ticket_id"] = "ش-٠٠٢"
    validate_classification_frame(frame, require_ticket_id=True)

    missing = frame.copy()
    missing.loc[0, "ticket_id"] = pd.NA
    with pytest.raises(ValueError, match="missing values in ticket_id"):
        validate_classification_frame(missing, require_ticket_id=True)

    empty = frame.copy()
    empty.loc[0, "ticket_id"] = ""
    with pytest.raises(ValueError, match="empty ticket_id"):
        validate_classification_frame(empty, require_ticket_id=True)

    duplicated = frame.copy()
    duplicated.loc[1, "ticket_id"] = "ID-001"
    with pytest.raises(ValueError, match="duplicate ticket_id"):
        validate_classification_frame(duplicated, require_ticket_id=True)


def test_ticket_id_column_remains_optional_only_when_caller_does_not_require_it():
    validate_classification_frame(_frame().drop(columns="ticket_id"))
    with pytest.raises(ValueError, match="ticket_id"):
        validate_classification_frame(_frame().drop(columns="ticket_id"), require_ticket_id=True)


def test_generated_splits_require_id_for_compatibility_with_existing_loader():
    with pytest.raises(ValueError, match="ticket_id"):
        _generate(_frame().drop(columns="ticket_id"))


def test_optional_metadata_is_preserved_by_existing_loader_but_not_used_as_features(tmp_path):
    result = _generate(_frame())
    output = tmp_path / "generated"
    write_split_generation(result, output)
    loaded = load_classification_splits(output)
    assert loaded.train.metadata["language"]
    assert loaded.train.metadata["queue"]
    assert len(loaded.train.metadata["language"]) == len(loaded.train.texts)


def test_loader_accepts_missing_optional_metadata_and_preserves_it():
    frame = _frame()
    frame.loc[0, "language"] = pd.NA
    splits_dir = Path("unused")
    assert splits_dir.name == "unused"
    # Use the explicit CSV contract; actual missing values are encoded by its null token.
    import tempfile

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for name in ("train", "validation", "test"):
            split = frame.copy()
            split["ticket_id"] = split["ticket_id"] + f"-{name}"
            split["ticket_text"] = split["ticket_text"] + f" {name}"
            write_classification_csv(split, root / f"{name}.csv")
        loaded = load_classification_splits(root)
        assert any(
            value is None
            for split in (loaded.train, loaded.validation, loaded.test)
            for value in split.metadata["language"]
        )


def test_duplicate_policy_reject_remove_report_and_conflicting_labels():
    frame = _frame()
    duplicate = frame.iloc[[0]].copy()
    duplicate["ticket_id"] = "extra-id"
    duplicated = pd.concat([frame, duplicate], ignore_index=True)
    with pytest.raises(ValueError, match="exact duplicate texts"):
        _generate(duplicated)
    removed = _generate(duplicated, duplicate_policy="remove")
    assert sum(removed.validation.row_counts.values()) == len(frame)
    assert removed.manifest["duplicate_text_count"] == 1

    conflicting = duplicate.copy()
    conflicting["type"] = "Request"
    conflict_frame = pd.concat([frame, conflicting], ignore_index=True)
    for policy in ("reject", "remove", "report"):
        with pytest.raises(ValueError, match="conflicting labels") as error:
            _generate(conflict_frame, duplicate_policy=policy)
        assert "artificial" not in str(error.value)
        assert "extra-id" not in str(error.value)


def test_report_policy_preserves_same_label_duplicate_only_if_it_stays_within_one_split():
    frame = _frame()
    duplicate = frame.iloc[[0]].copy()
    duplicate["ticket_id"] = "extra-id"
    duplicated = pd.concat([frame, duplicate], ignore_index=True)
    try:
        result = _generate(duplicated, duplicate_policy="report")
    except ValueError as error:
        assert "cross-split text overlap" in str(error)
    else:
        assert result.manifest["duplicate_text_count"] == 1


def test_duplicate_conflicts_are_rejected_within_and_across_partitions():
    frame = _frame()
    within = {name: frame.iloc[index:index + 8].copy() for name, index in zip(
        ("train", "validation", "test"), (0, 8, 16)
    )}
    within["train"].loc[within["train"].index[1], "ticket_text"] = within["train"].iloc[0]["ticket_text"]
    within["train"].loc[within["train"].index[1], "type"] = "Request"
    with pytest.raises(ValueError, match="conflicting labels"):
        validate_splits(within)

    across = {name: frame.iloc[index:index + 8].copy() for name, index in zip(
        ("train", "validation", "test"), (0, 8, 16)
    )}
    across["validation"].loc[across["validation"].index[0], "ticket_text"] = across["train"].iloc[0]["ticket_text"]
    across["validation"].loc[across["validation"].index[0], "type"] = "Request"
    with pytest.raises(ValueError, match="conflicting labels"):
        validate_splits(across)


def test_language_codes_are_normalized_allowlisted_and_missing_is_explicit():
    frame = _frame()
    frame.loc[0, "language"] = "EN"
    frame.loc[1, "language"] = pd.NA
    result = _generate(frame, allowed_languages=("en", "fr", "ar"))
    assert "en" in result.validation.language_distributions["train"]
    assert "<missing>" in result.validation.language_distributions["train"]
    assert result.splits["train"]["language"].dropna().eq("en").any()


@pytest.mark.parametrize("bad_language", ["english free text", "en_US", "person@example.com", "x"])
def test_malformed_language_is_rejected_without_echoing_value(bad_language):
    frame = _frame()
    frame.loc[0, "language"] = bad_language
    with pytest.raises(ValueError, match="malformed values") as error:
        _generate(frame)
    assert bad_language not in str(error.value)


def test_unknown_language_allowlist_error_is_aggregate_only():
    frame = _frame()
    frame.loc[0, "language"] = "zu"
    with pytest.raises(ValueError, match="outside the configured allowlist") as error:
        _generate(frame, allowed_languages=("en", "fr", "ar"))
    assert "zu" not in str(error.value)


def test_low_frequency_class_and_language_categories_are_suppressed_in_manifest():
    result = _generate(_frame(), minimum_metadata_count=5)
    encoded = json.dumps(result.manifest, ensure_ascii=False)
    assert "<suppressed>" in encoded
    assert result.validation.language_distributions is not None
    # Full counts remain local to the returned validation object; public manifest hides small cells.
    assert result.manifest["language_distributions"]["validation"].get("<suppressed>", 0) > 0


def test_manifest_records_allowlist_policy_without_publishing_language_codes():
    result = _generate(_frame(), allowed_languages=("en", "fr", "ar", "zz"))
    encoded = json.dumps(result.manifest, ensure_ascii=False)
    assert result.manifest["split_configuration"]["language_allowlist_policy"] == "configured"
    assert "allowed_languages" not in result.manifest["split_configuration"]
    assert '"zz"' not in encoded


def test_manifest_contains_no_raw_text_ids_language_errors_or_absolute_paths():
    result = _generate(_frame())
    encoded = json.dumps(result.manifest, ensure_ascii=False)
    for sensitive in ("synthetic-0-0", "artificial incident phrase", "D:\\", "C:\\Users"):
        assert sensitive not in encoded


def test_csv_contract_round_trips_literals_missing_unicode_quotes_commas_and_newlines(tmp_path):
    frame = _frame()
    literals = [
        "NA", "N/A", "NULL", "null", "None", "", "00123", "1e3",
        "é العربية", 'quoted "value", comma\nnext', CSV_NULL_TOKEN,
        CSV_ESCAPE_PREFIX + "literal",
    ]
    for index, value in enumerate(literals):
        frame.loc[index, "ticket_text"] = value
    frame.loc[10, "language"] = pd.NA
    before = _frame_digest(frame)
    path = tmp_path / "roundtrip.csv"
    write_classification_csv(frame, path)
    loaded = read_classification_csv(path)
    pd.testing.assert_frame_equal(
        frame.astype("string").reset_index(drop=True), loaded.reset_index(drop=True)
    )
    assert _frame_digest(loaded) == before
    raw = path.read_text(encoding="utf-8")
    assert CSV_NULL_TOKEN in raw
    assert "NA" in raw and "N/A" in raw and "NULL" in raw


def test_fingerprints_are_type_aware_order_independent_and_duplicate_sensitive():
    assert _canonical_value(1) != _canonical_value("1")
    assert _canonical_value(True) != _canonical_value(1)
    left = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    reordered_columns = left[["b", "a"]]
    reordered_rows = left.iloc[::-1]
    assert _frame_digest(left) == _frame_digest(reordered_columns)
    assert _frame_digest(left) == _frame_digest(reordered_rows)
    assert _frame_digest(left) != _frame_digest(pd.DataFrame({"a": ["1", 2], "b": ["x", "y"]}))
    assert _frame_digest(left) != _frame_digest(pd.concat([left, left.iloc[[0]]], ignore_index=True))


def test_unicode_fingerprint_uses_exact_codepoints_without_normalization():
    composed = pd.DataFrame({"ticket_text": ["é"], "type": ["Incident"]})
    decomposed = pd.DataFrame({"ticket_text": ["e\u0301"], "type": ["Incident"]})
    assert _frame_digest(composed) != _frame_digest(decomposed)


def test_train_only_fingerprint_is_distinct_and_stable_when_validation_changes():
    first = _generate(_frame())
    train = first.splits["train"]
    validation = first.splits["validation"]
    train_split = TextClassificationSplit(tuple(train.ticket_text), tuple(train.type))
    validation_split = TextClassificationSplit(
        tuple(validation.ticket_text), tuple(validation.type)
    )
    changed_validation = validation.copy()
    changed_validation.loc[0, "ticket_text"] += " synthetic-validation-change"
    changed_validation_split = TextClassificationSplit(
        tuple(changed_validation.ticket_text), tuple(changed_validation.type)
    )
    full_one = classification_dataset_fingerprint(
        {"train": train_split, "validation": validation_split},
        dataset_provenance="unit-test",
        dataset_version="v1",
    )
    full_two = classification_dataset_fingerprint(
        {"train": train_split, "validation": changed_validation_split},
        dataset_provenance="unit-test",
        dataset_version="v1",
    )
    assert first.manifest["training_data_fingerprint"] == splitting._train_only_fingerprint(
        train, provenance="unit-test", version="v1"
    )
    assert splitting._train_only_fingerprint(
        train, provenance="unit-test", version="v1"
    ) == splitting._train_only_fingerprint(
        train.copy(), provenance="unit-test", version="v1"
    )
    assert full_one != full_two


def test_output_preflight_rejects_input_collision_existing_destination_and_repo_path(tmp_path):
    output = tmp_path / "generated"
    output.mkdir()
    source = output / "source.csv"
    source.write_text("synthetic", encoding="utf-8")
    with pytest.raises(ValueError, match="contain or overwrite"):
        validate_output_target(output, input_path=source)
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        validate_output_target(occupied)
    with pytest.raises(ValueError, match="inside the repository"):
        validate_output_target(Path(__file__).resolve().parents[2] / "docs" / "blocked")


def test_writer_refuses_nonempty_and_empty_destinations_without_overwrite(tmp_path):
    result = _generate(_frame())
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "train.csv").write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_split_generation(result, occupied)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileExistsError):
        write_split_generation(result, empty)
    assert (occupied / "train.csv").read_text(encoding="utf-8") == "existing"


@pytest.mark.parametrize("failure_target", ["csv", "manifest"])
def test_writer_failure_cleans_staging_and_publishes_no_partial_output(tmp_path, monkeypatch, failure_target):
    result = _generate(_frame())
    output = tmp_path / f"failed-{failure_target}"
    if failure_target == "csv":
        original_write = splitting.write_classification_csv
        calls = 0

        def fail_csv(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("synthetic CSV write failure")
            return original_write(*args, **kwargs)
        monkeypatch.setattr(splitting, "write_classification_csv", fail_csv)
    else:
        def fail_manifest(*_args, **_kwargs):
            raise OSError("synthetic manifest write failure")
        monkeypatch.setattr(splitting, "_write_manifest", fail_manifest)
    with pytest.raises(OSError):
        write_split_generation(result, output)
    assert not output.exists()
    assert not list(tmp_path.glob(f".{output.name}.tmp-*"))


@pytest.mark.parametrize("failure_at", [1, 2, 3, 4])
def test_writer_failure_at_each_publication_rename_removes_unmarked_directory(
    tmp_path, monkeypatch, failure_at
):
    result = _generate(_frame())
    output = tmp_path / "publication-failure"
    original_rename = splitting.os.rename
    calls = 0

    def fail_second_rename(source, destination):
        nonlocal calls
        calls += 1
        if calls == failure_at:
            raise OSError("synthetic publication failure")
        return original_rename(source, destination)

    monkeypatch.setattr(splitting.os, "rename", fail_second_rename)
    with pytest.raises(OSError):
        write_split_generation(result, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".publication-failure.tmp-*"))


@pytest.mark.parametrize("failure_at", [1, 2, 3, 4])
@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_writer_cleans_or_strict_loader_rejects_interrupted_publication(
    tmp_path, monkeypatch, failure_at, interrupt
):
    result = _generate(_frame())
    output = tmp_path / f"interrupted-{failure_at}-{interrupt.__name__}"
    original_rename = splitting.os.rename
    calls = 0

    def interrupt_publication(source, destination):
        nonlocal calls
        calls += 1
        if calls == failure_at:
            raise interrupt()
        return original_rename(source, destination)

    monkeypatch.setattr(splitting.os, "rename", interrupt_publication)
    with pytest.raises(interrupt):
        write_split_generation(result, output)
    assert not output.exists()
    assert not list(tmp_path.glob(f".{output.name}.tmp-*"))
    with pytest.raises(ValueError, match="manifest is missing or invalid"):
        load_generated_classification_splits(output)


@pytest.mark.parametrize("mutation", ["text", "label", "metadata"])
def test_writer_rejects_mutated_generated_content_without_publishing_stale_fingerprints(
    tmp_path, mutation
):
    result = _generate(_frame())
    first_row = result.splits["train"].index[0]
    column = {"text": "ticket_text", "label": "type", "metadata": "language"}[mutation]
    result.splits["train"].loc[first_row, column] = (
        result.splits["train"].loc[first_row, column] + "-changed"
    )
    output = tmp_path / f"mutated-{mutation}"
    with pytest.raises(ValueError, match="changed after generation"):
        write_split_generation(result, output)
    assert not output.exists()


def test_writer_rejects_manifest_mutation_after_generation(tmp_path):
    result = _generate(_frame())
    result.manifest["dataset_version"] = "different-version"
    with pytest.raises(ValueError, match="changed after generation"):
        write_split_generation(result, tmp_path / "mutated-manifest")


def test_republication_does_not_damage_an_existing_valid_output(tmp_path):
    output = write_split_generation(_generate(_frame()), tmp_path / "existing-valid")
    before = {
        path.name: path.read_bytes()
        for path in output.parent.iterdir()
        if path.is_file()
    }
    with pytest.raises(FileExistsError):
        write_split_generation(_generate(_frame()), output.parent)
    after = {
        path.name: path.read_bytes()
        for path in output.parent.iterdir()
        if path.is_file()
    }
    assert after == before


def test_writer_reorders_rows_and_records_fingerprints_for_exact_published_csvs(tmp_path):
    result = _generate(_frame())
    original_fingerprint = result.manifest["split_fingerprint"]
    result.splits["train"] = result.splits["train"].iloc[::-1].reset_index(drop=True)
    output = write_split_generation(result, tmp_path / "reordered")
    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert manifest["split_fingerprint"] == original_fingerprint
    for filename, digest in manifest["split_csv_sha256"].items():
        import hashlib

        assert digest == "sha256:" + hashlib.sha256(
            (output.parent / filename).read_bytes()
        ).hexdigest()
    loaded = load_generated_classification_splits(output.parent)
    assert len(loaded.train.texts) == manifest["row_counts"]["train"]


def test_strict_loader_accepts_valid_generated_publication(tmp_path):
    result = _generate(_frame())
    output = write_split_generation(result, tmp_path / "valid-generated")
    loaded = load_generated_classification_splits(output.parent)
    assert loaded.train.texts == tuple(result.splits["train"]["ticket_text"])
    assert loaded.train.metadata["language"]


def test_strict_loader_accepts_generator_valid_rare_class_partitions(tmp_path):
    result = _generate(
        _frame(rows_per_label=1),
        train_ratio=0.5,
        validation_ratio=0.25,
        test_ratio=0.25,
    )
    output = write_split_generation(result, tmp_path / "rare-generated")
    loaded = load_generated_classification_splits(output.parent)
    assert set(loaded.train.labels + loaded.validation.labels + loaded.test.labels) == set(LABELS)
    with pytest.raises(ValueError, match="missing labels"):
        load_classification_splits(output.parent)


def _write_legacy_split_directory(directory):
    directory.mkdir()
    frame = _frame()
    for name, offset in (("train", 0), ("validation", 100), ("test", 200)):
        current = frame.copy()
        current["ticket_id"] = current["ticket_id"] + f"-{name}"
        current["ticket_text"] = current["ticket_text"] + f" {name}-{offset}"
        write_classification_csv(current, directory / f"{name}.csv")


def test_legacy_loader_remains_supported_but_strict_loader_requires_manifest(tmp_path):
    directory = tmp_path / "legacy"
    _write_legacy_split_directory(directory)
    assert len(load_classification_splits(directory).train.texts) == len(_frame())
    with pytest.raises(ValueError, match="manifest is missing or invalid"):
        load_generated_classification_splits(directory)


def test_strict_loader_rejects_missing_split_file(tmp_path):
    result = _generate(_frame())
    output = write_split_generation(result, tmp_path / "missing-file")
    (output.parent / "test.csv").unlink()
    with pytest.raises(ValueError, match="publication is incomplete"):
        load_generated_classification_splits(output.parent)


def test_strict_loader_rejects_modified_csv_after_publication(tmp_path):
    output = write_split_generation(_generate(_frame()), tmp_path / "modified-csv")
    with (output.parent / "train.csv").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="file fingerprint validation failed"):
        load_generated_classification_splits(output.parent)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("split_fingerprint", "sha256:" + "0" * 64, "content fingerprint"),
        ("row_counts", {"train": 1, "validation": 1, "test": 1}, "row counts"),
        ("split_columns", ["ticket_text", "type"], "schema"),
        ("class_distributions", {}, "class summaries"),
        ("manifest_schema_version", "old-version", "version is unsupported"),
    ],
)
def test_strict_loader_rejects_inconsistent_manifest_fields(
    tmp_path, field, value, message
):
    output = write_split_generation(
        _generate(_frame()), tmp_path / f"invalid-manifest-{field}"
    )
    manifest = json.loads(output.read_text(encoding="utf-8"))
    manifest[field] = value
    manifest["manifest_integrity_sha256"] = _manifest_integrity_sha256(manifest)
    output.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_generated_classification_splits(output.parent)


@pytest.mark.parametrize(
    ("field", "nested_field"),
    [
        ("dataset_name", None),
        ("split_configuration", "random_seed"),
        ("runtime", "pandas_version"),
        ("code_provenance", "fingerprint_scope"),
        ("row_counts", "test"),
    ],
)
def test_strict_loader_rejects_missing_manifest_provenance_or_config_fields(
    tmp_path, field, nested_field
):
    output = write_split_generation(
        _generate(_frame()), tmp_path / f"missing-{field}-{nested_field}"
    )
    manifest = json.loads(output.read_text(encoding="utf-8"))
    if nested_field is None:
        manifest.pop(field)
    else:
        manifest[field].pop(nested_field)
    manifest["manifest_integrity_sha256"] = _manifest_integrity_sha256(manifest)
    output.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required fields|invalid"):
        load_generated_classification_splits(output.parent)


def test_strict_loader_rejects_unmanifested_files(tmp_path):
    output = write_split_generation(_generate(_frame()), tmp_path / "extra-file")
    (output.parent / "unexpected.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unmanifested files"):
        load_generated_classification_splits(output.parent)


def test_failed_cleanup_is_observable_and_strict_loader_rejects_incomplete_output(
    tmp_path, monkeypatch
):
    result = _generate(_frame())
    output = tmp_path / "cleanup-failure"
    original_rename = splitting.os.rename
    original_rmtree = splitting.shutil.rmtree
    calls = 0

    def fail_second_rename(source, destination):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("synthetic publication failure")
        return original_rename(source, destination)

    def fail_output_cleanup(path, *args, **kwargs):
        if Path(path) == output:
            raise PermissionError("synthetic cleanup failure")
        return original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(splitting.os, "rename", fail_second_rename)
    monkeypatch.setattr(splitting.shutil, "rmtree", fail_output_cleanup)
    with pytest.warns(RuntimeWarning, match="best-effort cleanup failed"):
        with pytest.raises(OSError, match="synthetic publication failure"):
            write_split_generation(result, output)
    assert output.exists()
    assert not (output / "manifest.json").exists()
    with pytest.raises(ValueError, match="manifest is missing or invalid"):
        load_generated_classification_splits(output)
    original_rmtree(output)


def test_cli_output_is_concise_and_does_not_include_paths_or_language_values(tmp_path):
    input_path = tmp_path / "private-user-path" / "synthetic.csv"
    input_path.parent.mkdir()
    output = tmp_path / "private-output"
    frame = _frame()
    frame.loc[0, "language"] = "zu"
    write_classification_csv(frame, input_path)
    result = subprocess.run(
        [sys.executable, "scripts/create_classification_splits.py", "--input", str(input_path),
         "--output-dir", str(output)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "generated successfully" in result.stdout
    assert str(tmp_path) not in result.stdout
    assert "private-user-path" not in result.stdout
    assert '"zu"' not in result.stdout
    assert "artificial" not in result.stdout


def test_cli_rejects_input_output_collision_before_reading_or_writing(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    source = output / "train.csv"
    source.write_text("synthetic", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "scripts/create_classification_splits.py", "--input", str(source),
         "--output-dir", str(output)],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "contain or overwrite" in result.stderr
    assert source.read_text(encoding="utf-8") == "synthetic"


def test_cli_refuses_existing_output_and_has_no_overwrite_option(tmp_path):
    source = tmp_path / "source.csv"
    write_classification_csv(_frame(), source)
    output = tmp_path / "existing"
    output.mkdir()
    (output / "train.csv").write_text("preserve", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "scripts/create_classification_splits.py", "--input", str(source),
         "--output-dir", str(output)],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "already exists" in result.stderr
    assert "--overwrite" not in _parser_help()
    assert (output / "train.csv").read_text(encoding="utf-8") == "preserve"


def test_output_symlink_into_repository_is_resolved_and_rejected(tmp_path):
    link = tmp_path / "repository-link"
    repository_docs = Path(__file__).resolve().parents[2] / "docs"
    try:
        link.symlink_to(repository_docs, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlink creation is unavailable on this Windows account")
    with pytest.raises(ValueError, match="inside the repository"):
        validate_output_target(link / "generated")


def _parser_help() -> str:
    result = subprocess.run(
        [sys.executable, "scripts/create_classification_splits.py", "--help"],
        capture_output=True,
        text=True,
    )
    return result.stdout
