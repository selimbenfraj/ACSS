"""Aggregate-only classification error analysis; never returns example text."""

from __future__ import annotations

from collections import Counter
from typing import Sequence

from ai_engine.classification.baselines import (
    LABEL_ORDER,
    calculate_classification_metrics,
)


def analyze_classification_errors(
    labels: Sequence[str],
    predictions: Sequence[str],
    *,
    languages: Sequence[str] | None = None,
    texts: Sequence[str] | None = None,
) -> dict[str, object]:
    """Summarize class, language, confusion-pair and optional length errors.

    Input text is used only to calculate character-length buckets. Neither text
    nor ticket identifiers are included in the returned report.
    """
    if not labels or len(labels) != len(predictions):
        raise ValueError("Labels and predictions must be non-empty and equally sized")
    if languages is not None and len(languages) != len(labels):
        raise ValueError("Language values must align with evaluation rows")
    if texts is not None and len(texts) != len(labels):
        raise ValueError("Texts must align with evaluation rows")

    overall = calculate_classification_metrics(list(labels), list(predictions))
    false_negatives = Counter()
    false_positives = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    for actual, predicted in zip(labels, predictions, strict=True):
        if actual != predicted:
            false_negatives[actual] += 1
            false_positives[predicted] += 1
            pair_counts[tuple(sorted((actual, predicted)))] += 1

    by_language: dict[str, object] = {}
    if languages is not None:
        for language in sorted(set(languages)):
            indices = [i for i, value in enumerate(languages) if value == language]
            y_true = [labels[i] for i in indices]
            y_pred = [predictions[i] for i in indices]
            metrics = calculate_classification_metrics(y_true, y_pred)
            lang_fn = Counter()
            lang_fp = Counter()
            for actual, predicted in zip(y_true, y_pred, strict=True):
                if actual != predicted:
                    lang_fn[actual] += 1
                    lang_fp[predicted] += 1
            by_language[language] = {
                "support": len(indices),
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "false_negatives_by_true_class": {
                    label: int(lang_fn[label]) for label in LABEL_ORDER
                },
                "false_positives_by_predicted_class": {
                    label: int(lang_fp[label]) for label in LABEL_ORDER
                },
                "per_class": metrics["per_class"],
            }

    by_length: dict[str, object] | None = None
    if texts is not None:
        bins: dict[str, list[int]] = {"short_lt_80": [], "medium_80_199": [], "long_200_plus": []}
        for index, text in enumerate(texts):
            length = len(text)
            key = "short_lt_80" if length < 80 else "medium_80_199" if length < 200 else "long_200_plus"
            bins[key].append(index)
        by_length = {}
        for bucket, indices in bins.items():
            if not indices:
                continue
            y_true = [labels[i] for i in indices]
            y_pred = [predictions[i] for i in indices]
            metrics = calculate_classification_metrics(y_true, y_pred)
            by_length[bucket] = {
                "support": len(indices),
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "errors": sum(a != p for a, p in zip(y_true, y_pred, strict=True)),
            }

    return {
        "metrics": {
            name: overall[name]
            for name in (
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "precision_weighted",
                "recall_weighted",
                "f1_weighted",
            )
        },
        "per_class": overall["per_class"],
        "false_negatives_by_true_class": {
            label: int(false_negatives[label]) for label in LABEL_ORDER
        },
        "false_positives_by_predicted_class": {
            label: int(false_positives[label]) for label in LABEL_ORDER
        },
        "confusion_matrix": overall["confusion_matrix"],
        "labels": list(LABEL_ORDER),
        "most_confused_class_pairs": [
            {"classes": list(pair), "errors": int(count)}
            for pair, count in pair_counts.most_common()
        ],
        "by_language": by_language,
        "by_character_length": by_length,
        "privacy": "Aggregate counts and metrics only; no text or row identifiers are returned.",
    }
