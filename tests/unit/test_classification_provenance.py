import json

import pytest

from ai_engine.classification.data import TextClassificationSplit
from ai_engine.classification.provenance import (
    classification_dataset_fingerprint,
    collect_runtime_metadata,
)


def _splits():
    return {
        "train": TextClassificationSplit(("synthetic alpha", "synthetic beta"), ("A", "B")),
        "validation": TextClassificationSplit(("synthetic gamma",), ("A",)),
    }


def _fingerprint(splits):
    return classification_dataset_fingerprint(
        splits,
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
    )


def test_dataset_fingerprint_is_stable_and_covers_content_labels_and_provenance():
    splits = _splits()
    original = _fingerprint(splits)

    assert original.startswith("sha256:")
    assert len(original.removeprefix("sha256:")) == 64
    assert original == _fingerprint(dict(reversed(list(splits.items()))))
    assert "synthetic alpha" not in original

    changed_text = dict(splits)
    changed_text["train"] = TextClassificationSplit(
        ("synthetic changed", "synthetic beta"), ("A", "B")
    )
    assert _fingerprint(changed_text) != original

    changed_label = dict(splits)
    changed_label["train"] = TextClassificationSplit(
        splits["train"].texts, ("B", "B")
    )
    assert _fingerprint(changed_label) != original

    reordered = dict(splits)
    reordered["train"] = TextClassificationSplit(
        tuple(reversed(splits["train"].texts)),
        tuple(reversed(splits["train"].labels)),
    )
    assert _fingerprint(reordered) != original

    assert classification_dataset_fingerprint(
        splits, dataset_provenance="approved-synthetic", dataset_version="synthetic-v1"
    ) != original
    assert classification_dataset_fingerprint(
        splits, dataset_provenance="synthetic", dataset_version="synthetic-v2"
    ) != original


@pytest.mark.parametrize(
    "splits",
    [
        {},
        {"train": TextClassificationSplit((), ())},
        {"train": TextClassificationSplit(("text",), ())},
        {"train": TextClassificationSplit(("  ",), ("A",))},
    ],
)
def test_dataset_fingerprint_rejects_empty_or_malformed_splits(splits):
    with pytest.raises((TypeError, ValueError)):
        _fingerprint(splits)


def test_runtime_metadata_is_small_serializable_and_tolerates_missing_packages(
    monkeypatch,
):
    import ai_engine.classification.provenance as provenance

    monkeypatch.setenv("ACSS_PROVENANCE_SECRET_SENTINEL", "must-not-be-captured")
    monkeypatch.setattr(
        provenance,
        "_package_version",
        lambda distribution: None if distribution in {"acss", "skops", "transformers"}
        else f"test-{distribution}",
    )

    metadata = collect_runtime_metadata()
    serialized = json.dumps(metadata, sort_keys=True)

    assert metadata["python_version"]
    assert metadata["python_implementation"]
    assert set(metadata["operating_system"]) == {"system", "release"}
    assert metadata["acss_distribution_version"] is None
    assert metadata["package_versions"]["skops"] is None
    assert metadata["package_versions"]["transformers"] is None
    assert "must-not-be-captured" not in serialized
    assert "ACSS_PROVENANCE_SECRET_SENTINEL" not in serialized
    assert "environment" not in metadata
