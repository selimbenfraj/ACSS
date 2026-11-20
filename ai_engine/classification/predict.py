"""Persistence and inference helpers for complete classification pipelines."""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_is_fitted

from ai_engine.classification.pii import PIIAnonymizer


def save_classifier(model: Pipeline, path: str | Path) -> Path:
    """Persist the complete text vectorizer and classifier pipeline."""
    if not isinstance(model, Pipeline) or not {"pii", "tfidf", "classifier"}.issubset(
        model.named_steps
    ):
        raise TypeError("model must contain PII, TF-IDF, and classifier steps")
    if (
        not isinstance(model.named_steps["pii"], PIIAnonymizer)
        or not isinstance(model.named_steps["tfidf"], TfidfVectorizer)
        or not isinstance(
            model.named_steps["classifier"], (LinearSVC, LogisticRegression)
        )
    ):
        raise TypeError(
            "Pipeline must contain PIIAnonymizer, TfidfVectorizer, and a supported linear classifier"
        )
    check_is_fitted(model)
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)
    return destination.resolve()


def load_classifier(path: str | Path) -> Pipeline:
    """Load a previously saved complete classification pipeline."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Classifier artifact not found: {source}")
    model = joblib.load(source)
    if not isinstance(model, Pipeline) or not {"pii", "tfidf", "classifier"}.issubset(
        model.named_steps
    ):
        raise ValueError("Artifact does not contain the PII, TF-IDF, and classification steps")
    if (
        not isinstance(model.named_steps["pii"], PIIAnonymizer)
        or not isinstance(model.named_steps["tfidf"], TfidfVectorizer)
        or not isinstance(
            model.named_steps["classifier"], (LinearSVC, LogisticRegression)
        )
    ):
        raise ValueError(
            "Artifact does not contain PIIAnonymizer, TfidfVectorizer, and a supported linear classifier"
        )
    check_is_fitted(model)
    return model


def predict_text(model: Pipeline, text: str) -> str:
    """Return the predicted label for one raw text, without logging its content."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    prediction = model.predict([text])
    return str(prediction[0])
