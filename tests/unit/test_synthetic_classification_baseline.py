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


def test_synthetic_dataset_has_valid_language_specific_unicode():
    examples = build_synthetic_dataset()

    assert len(examples) == 48
    assert {example.label for example in examples} == set(LABELS)
    assert {example.language for example in examples} == set(LANGUAGES)
    assert all(isinstance(example.text, str) and example.text.strip() for example in examples)

    french_text = " ".join(example.text for example in examples if example.language == "fr")
    assert all(chr(codepoint) in french_text for codepoint in (0x00E9, 0x00E8, 0x00EA, 0x00E0, 0x00E7))
    assert "cr\u00e9er" in french_text.casefold()

    arabic_examples = [example for example in examples if example.language == "ar"]
    assert len(arabic_examples) == 16
    assert all(
        any("\u0600" <= character <= "\u06ff" for character in example.text)
        for example in arabic_examples
    )

    # Match known UTF-8-as-wrong-codepage signatures without rejecting valid text.
    mojibake_markers = (
        "\u00c3\u0192",  # Ãƒ
        "\u00c3\u201a",  # Ã‚
        "\u00c3\u00d8",  # Ã˜
        "\u00c3\u00d9",  # Ã™
    )
    assert not any(marker in example.text for marker in mojibake_markers for example in examples)

    first_splits = create_synthetic_splits(examples)
    second_splits = create_synthetic_splits(examples)
    assert {
        name: tuple(item.sample_id for item in split.examples)
        for name, split in first_splits.items()
    } == {
        name: tuple(item.sample_id for item in split.examples)
        for name, split in second_splits.items()
    }
    assert len({example.text for example in examples}) == len(examples)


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
