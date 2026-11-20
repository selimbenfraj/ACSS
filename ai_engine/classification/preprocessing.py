"""Composable preprocessing and estimator construction for ticket types."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from numbers import Real
from typing import Literal

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ai_engine.classification.pii import PIIAnonymizer


@dataclass(frozen=True)
class TfidfSvmConfig:
    """Effective TF-IDF and Linear SVM hyperparameters."""

    max_features: int = 50_000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2
    max_df: float = 1.0
    sublinear_tf: bool = True
    class_weight: str | None = "balanced"
    c: float = 1.0
    random_state: int = 42

    def __post_init__(self) -> None:
        if isinstance(self.max_features, bool) or not isinstance(self.max_features, int) or self.max_features < 1:
            raise ValueError("max_features must be positive")
        if isinstance(self.min_df, bool) or not isinstance(self.min_df, int) or self.min_df < 1:
            raise ValueError("min_df must be positive")
        if (
            not isinstance(self.ngram_range, tuple)
            or len(self.ngram_range) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in self.ngram_range)
            or self.ngram_range[0] < 1
            or self.ngram_range[1] < self.ngram_range[0]
        ):
            raise ValueError("ngram_range must contain a valid positive range")
        if (
            isinstance(self.max_df, bool)
            or not isinstance(self.max_df, Real)
            or not math.isfinite(self.max_df)
            or not 0 < self.max_df <= 1
        ):
            raise ValueError("max_df must be finite and in (0, 1]")
        if (
            isinstance(self.c, bool)
            or not isinstance(self.c, Real)
            or not math.isfinite(self.c)
            or self.c <= 0
        ):
            raise ValueError("c must be finite and positive")
        if self.class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'")
        if isinstance(self.random_state, bool) or not isinstance(self.random_state, int) or self.random_state < 0:
            raise ValueError("random_state must be a non-negative integer")
        if not isinstance(self.sublinear_tf, bool):
            raise ValueError("sublinear_tf must be a boolean")

    def to_dict(self) -> dict[str, object]:
        """Return a serialization-friendly snapshot of the effective config."""
        result = asdict(self)
        result["ngram_range"] = list(self.ngram_range)
        return result


@dataclass(frozen=True)
class ClassificationEstimatorConfig:
    """Small estimator selector with shared TF-IDF and classifier settings."""

    estimator: Literal["LinearSVC", "LogisticRegression"] = "LinearSVC"
    tfidf: TfidfSvmConfig = field(default_factory=TfidfSvmConfig)
    logistic_max_iter: int = 1000

    def __post_init__(self) -> None:
        if not isinstance(self.estimator, str) or self.estimator not in {
            "LinearSVC",
            "LogisticRegression",
        }:
            raise ValueError("estimator must be LinearSVC or LogisticRegression")
        if (
            isinstance(self.logistic_max_iter, bool)
            or not isinstance(self.logistic_max_iter, int)
            or self.logistic_max_iter < 1
        ):
            raise ValueError("logistic_max_iter must be a positive integer")
        if not isinstance(self.tfidf, TfidfSvmConfig):
            raise TypeError("tfidf must be a TfidfSvmConfig")

    def to_dict(self) -> dict[str, object]:
        classifier = {
            "C": self.tfidf.c,
            "class_weight": self.tfidf.class_weight,
            "random_state": self.tfidf.random_state,
        }
        if self.estimator == "LinearSVC":
            classifier["max_iter"] = 1000
        else:
            classifier.update(
                {"max_iter": self.logistic_max_iter, "solver": "lbfgs"}
            )
        return {
            "estimator": self.estimator,
            "tfidf": self.tfidf.to_dict(),
            "classifier": classifier,
        }


def build_tfidf_svm_pipeline(
    config: TfidfSvmConfig | None = None,
) -> Pipeline:
    """Build a full text-to-label pipeline; fitting learns TF-IDF from train only."""
    return build_classification_pipeline(
        ClassificationEstimatorConfig(estimator="LinearSVC", tfidf=config or TfidfSvmConfig())
    )


def build_classification_pipeline(
    config: ClassificationEstimatorConfig | None = None,
) -> Pipeline:
    """Build PII → TF-IDF → selected linear classifier pipeline."""
    effective = config or ClassificationEstimatorConfig()
    vectorizer_config = effective.tfidf
    classifier = (
        LinearSVC(
            C=vectorizer_config.c,
            class_weight=vectorizer_config.class_weight,
            random_state=vectorizer_config.random_state,
            max_iter=1000,
        )
        if effective.estimator == "LinearSVC"
        else LogisticRegression(
            C=vectorizer_config.c,
            class_weight=vectorizer_config.class_weight,
            random_state=vectorizer_config.random_state,
            max_iter=effective.logistic_max_iter,
            solver="lbfgs",
        )
    )
    return Pipeline(
        steps=[
            ("pii", PIIAnonymizer(default_phone_region="TN")),
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=vectorizer_config.max_features,
                    ngram_range=vectorizer_config.ngram_range,
                    min_df=vectorizer_config.min_df,
                    max_df=vectorizer_config.max_df,
                    sublinear_tf=vectorizer_config.sublinear_tf,
                ),
            ),
            ("classifier", classifier),
        ]
    )
