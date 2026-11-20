from collections import Counter

from scripts.synthetic_classification_baseline import (
    LABELS,
    LANGUAGES,
    build_synthetic_dataset,
    create_synthetic_splits,
    run_baseline,
)


def test_synthetic_dataset_is_balanced_multilingual_and_split_without_leakage():
    examples = build_synthetic_dataset()
    splits = create_synthetic_splits(examples)

    assert len(examples) == 48
    assert Counter(example.label for example in examples) == dict.fromkeys(LABELS, 12)
    assert Counter(example.language for example in examples) == dict.fromkeys(LANGUAGES, 16)
    assert {name: len(split.examples) for name, split in splits.items()} == {
        "train": 24,
        "validation": 12,
        "test": 12,
    }
    for split in splits.values():
        assert Counter(split.labels) == dict.fromkeys(LABELS, len(split.examples) // 4)
        assert {example.language for example in split.examples} == set(LANGUAGES)

    ids = [{item.sample_id for item in split.examples} for split in splits.values()]
    texts = [{item.text for item in split.examples} for split in splits.values()]
    assert not ids[0] & ids[1] and not ids[0] & ids[2] and not ids[1] & ids[2]
    assert not texts[0] & texts[1] and not texts[0] & texts[2] and not texts[1] & texts[2]


def test_synthetic_baseline_metrics_and_persisted_pipeline():
    result = run_baseline()

    assert result["dataset_kind"] == "synthetic_only_not_acss_distribution"
    assert result["anonymizer_version"] == "1.0.0"
    assert result["vocabulary_sensitive_token_leaks"] == 0
    assert result["predictions_preserved_after_reload"] is True
    for split_name in ("validation", "test"):
        metrics = result[split_name]
        assert metrics["accuracy"] == 1.0
        assert metrics["precision_macro"] == 1.0
        assert metrics["recall_macro"] == 1.0
        assert metrics["f1_macro"] == 1.0
        assert metrics["f1_weighted"] == 1.0
        assert metrics["labels"] == sorted(LABELS)
        assert metrics["confusion_matrix"] == [
            [3, 0, 0, 0],
            [0, 3, 0, 0],
            [0, 0, 3, 0],
            [0, 0, 0, 3],
        ]
