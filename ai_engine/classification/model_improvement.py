"""Small, controlled LinearSVC experiment set for the Chapter 28 workflow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from ai_engine.classification.pii import PIIAnonymizer


@dataclass(frozen=True)
class ImprovementCandidate:
    """One named pipeline and its JSON-serializable experiment settings."""

    name: str
    model: Pipeline
    configuration: dict[str, object]


def _word_vectorizer(*, max_features: int = 50_000, min_df: int = 2) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=1.0,
        max_features=max_features,
        sublinear_tf=True,
        norm="l2",
        lowercase=True,
    )


def _char_vectorizer(*, max_features: int = 50_000) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_df=1.0,
        max_features=max_features,
        sublinear_tf=True,
        norm="l2",
        lowercase=True,
    )


def _pipeline(
    features: TfidfVectorizer | FeatureUnion,
    *,
    c: float = 1.0,
    class_weight: str | None = "balanced",
) -> Pipeline:
    return Pipeline(
        steps=[
            ("pii", PIIAnonymizer(default_phone_region="TN")),
            ("features", features),
            (
                "classifier",
                LinearSVC(
                    C=c,
                    class_weight=class_weight,
                    random_state=42,
                    max_iter=1000,
                ),
            ),
        ]
    )


def build_improvement_candidates() -> dict[str, ImprovementCandidate]:
    """Build eight fixed experiments; no test data or search framework involved."""
    definitions: list[
        tuple[
            str,
            TfidfVectorizer | FeatureUnion,
            float,
            str | None,
            dict[str, object],
        ]
    ] = [
        (
            "baseline_word_balanced",
            _word_vectorizer(),
            1.0,
            "balanced",
            {"experiment": "baseline", "features": "word", "max_features": 50_000, "min_df": 2},
        ),
        (
            "class_weight_none",
            _word_vectorizer(),
            1.0,
            None,
            {"experiment": "A_class_weight", "features": "word", "class_weight": None},
        ),
        (
            "word_max_features_25000",
            _word_vectorizer(max_features=25_000),
            1.0,
            "balanced",
            {"experiment": "B_tfidf", "features": "word", "max_features": 25_000, "min_df": 2},
        ),
        (
            "word_min_df_3",
            _word_vectorizer(min_df=3),
            1.0,
            "balanced",
            {"experiment": "B_tfidf", "features": "word", "max_features": 50_000, "min_df": 3},
        ),
        (
            "char_only_3_5",
            _char_vectorizer(),
            1.0,
            "balanced",
            {"experiment": "C_character_ngrams", "features": "char_wb", "char_ngram_range": [3, 5], "max_features": 50_000, "min_df": 2},
        ),
        (
            "word_char_3_5",
            FeatureUnion(
                [("word", _word_vectorizer()), ("char", _char_vectorizer())],
                n_jobs=1,
            ),
            1.0,
            "balanced",
            {"experiment": "C_character_ngrams", "features": "word+char_wb", "word_ngram_range": [1, 2], "char_ngram_range": [3, 5]},
        ),
        (
            "linear_svc_c_0_1",
            _word_vectorizer(),
            0.1,
            "balanced",
            {"experiment": "D_regularization", "features": "word", "C": 0.1},
        ),
        (
            "linear_svc_c_10",
            _word_vectorizer(),
            10.0,
            "balanced",
            {"experiment": "D_regularization", "features": "word", "C": 10.0},
        ),
    ]
    return {
        name: ImprovementCandidate(
            name=name,
            model=_pipeline(features, c=c, class_weight=class_weight),
            configuration={
                **configuration,
                "C": c,
                "class_weight": class_weight,
                "random_state": 42,
                "max_iter": 1000,
                "pii_anonymizer_version": "1.0.0",
            },
        )
        for name, features, c, class_weight, configuration in definitions
    }


def select_improvement_candidate(
    metrics_by_name: Mapping[str, Mapping[str, object]],
) -> str:
    """Select by validation macro-F1, accuracy, then stable declaration order."""
    candidates = build_improvement_candidates()
    if not metrics_by_name or set(metrics_by_name) != set(candidates):
        raise ValueError("Selection requires metrics for the complete candidate set")
    order = {name: position for position, name in enumerate(metrics_by_name)}
    return max(
        metrics_by_name,
        key=lambda name: (
            float(metrics_by_name[name]["f1_macro"]),
            float(metrics_by_name[name]["accuracy"]),
            -order[name],
        ),
    )
