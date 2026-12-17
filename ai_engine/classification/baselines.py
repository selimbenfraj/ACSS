"""Comparable, local text-classification baselines for approved datasets.

This module deliberately accepts already validated train and validation
partitions. It never reads datasets, selects using test data, or logs inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Mapping

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ai_engine.classification.data import EXPECTED_LABELS, TextClassificationSplit
from ai_engine.classification.pii import PIIAnonymizer
from ai_engine.classification.preprocessing import TfidfSvmConfig


LABEL_ORDER = ("Change", "Incident", "Problem", "Request")
BASELINE_ORDER = ("DummyClassifier", "MultinomialNB", "LogisticRegression", "LinearSVC")
SELECTION_ORDER = ("LinearSVC", "LogisticRegression", "MultinomialNB", "DummyClassifier")


@dataclass(frozen=True)
class BaselineFit:
    """Fitted complete pipeline and validation results for one candidate."""

    name: str
    model: Pipeline
    duration_seconds: float
    validation_metrics: dict[str, object]


def build_baseline(name: str, config: TfidfSvmConfig | None = None) -> Pipeline:
    """Build a common PII → TF-IDF → classifier pipeline."""
    effective = config or TfidfSvmConfig()
    classifiers = {
        "DummyClassifier": DummyClassifier(strategy="most_frequent"),
        "MultinomialNB": MultinomialNB(alpha=1.0),
        "LogisticRegression": LogisticRegression(
            C=effective.c,
            class_weight=effective.class_weight,
            random_state=effective.random_state,
            max_iter=1000,
            solver="lbfgs",
        ),
        "LinearSVC": LinearSVC(
            C=effective.c,
            class_weight=effective.class_weight,
            random_state=effective.random_state,
            max_iter=1000,
        ),
    }
    try:
        classifier = classifiers[name]
    except KeyError:
        raise ValueError(f"Unsupported baseline name: {name}") from None
    return Pipeline(
        steps=[
            ("pii", PIIAnonymizer(default_phone_region="TN")),
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=effective.max_features,
                    ngram_range=effective.ngram_range,
                    min_df=effective.min_df,
                    max_df=effective.max_df,
                    norm="l2",
                    lowercase=True,
                    sublinear_tf=effective.sublinear_tf,
                ),
            ),
            ("classifier", classifier),
        ]
    )


def calculate_classification_metrics(
    y_true: tuple[str, ...] | list[str], y_pred: tuple[str, ...] | list[str]
) -> dict[str, object]:
    """Return contract scalar, per-class and aggregate report metrics."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Metric inputs must be non-empty sequences of equal length")
    if not set(y_true).issubset(EXPECTED_LABELS) or not set(y_pred).issubset(EXPECTED_LABELS):
        raise ValueError("Metric inputs contain an invalid classification label set")
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true, y_pred, labels=LABEL_ORDER, average="weighted", zero_division=0
        )
    )
    report = classification_report(
        y_true,
        y_pred,
        labels=LABEL_ORDER,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1_score": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in LABEL_ORDER
        },
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=LABEL_ORDER
        ).tolist(),
        "labels": list(LABEL_ORDER),
    }


def evaluate_baseline(
    model: Pipeline, split: TextClassificationSplit
) -> tuple[dict[str, object], list[str]]:
    """Evaluate on one explicitly supplied partition and return metrics/predictions."""
    predictions = [str(value) for value in model.predict(list(split.texts))]
    return calculate_classification_metrics(list(split.labels), predictions), predictions


def fit_baseline_candidates(
    train: TextClassificationSplit,
    validation: TextClassificationSplit,
    *,
    config: TfidfSvmConfig | None = None,
) -> dict[str, BaselineFit]:
    """Fit every candidate on train and compare it on validation only."""
    if not isinstance(train, TextClassificationSplit) or not isinstance(
        validation, TextClassificationSplit
    ):
        raise TypeError("train and validation must be TextClassificationSplit values")
    if not train.texts or len(train.texts) != len(train.labels):
        raise ValueError("Training split must contain equally sized non-empty inputs")
    if not validation.texts or len(validation.texts) != len(validation.labels):
        raise ValueError("Validation split must contain equally sized non-empty inputs")
    if set(train.labels) != EXPECTED_LABELS or set(validation.labels) != EXPECTED_LABELS:
        raise ValueError("Train and validation splits must contain all expected labels")
    effective = config or TfidfSvmConfig()
    results: dict[str, BaselineFit] = {}
    for name in BASELINE_ORDER:
        model = build_baseline(name, effective)
        started = perf_counter()
        model.fit(list(train.texts), list(train.labels))
        duration = perf_counter() - started
        metrics, _ = evaluate_baseline(model, validation)
        results[name] = BaselineFit(name, model, duration, metrics)
    return results


def select_baseline(candidates: Mapping[str, BaselineFit]) -> BaselineFit:
    """Select by validation macro-F1, then accuracy, then fixed preference."""
    if not candidates:
        raise ValueError("At least one fitted candidate is required")
    if set(candidates) - set(SELECTION_ORDER):
        raise ValueError("Candidate set contains an unsupported baseline")
    preference = {name: index for index, name in enumerate(SELECTION_ORDER)}
    return max(
        candidates.values(),
        key=lambda candidate: (
            float(candidate.validation_metrics["f1_macro"]),
            float(candidate.validation_metrics["accuracy"]),
            -preference[candidate.name],
        ),
    )
