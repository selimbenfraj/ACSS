"""Load trained ACSS sklearn artifacts; fall back transparently if absent."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
from app.config import settings
from app.services.triage import classify as rules_classify


@lru_cache(maxsize=3)
def _load(task: str, model_dir: str):
    if task not in {"priority", "queue", "type"}:
        raise ValueError(f"Unsupported classification task: {task}")
    path = Path(model_dir) / f"multilingual_{task}.joblib"
    if not path.is_file():
        raise FileNotFoundError(path)
    return joblib.load(path)


def predict_ticket(text: str) -> dict:
    value = (text or "").strip()
    if not value:
        raise ValueError("Ticket text must not be empty")
    outputs = {}
    model_dir = str(Path(settings.model_dir).resolve())
    for task in ("priority", "queue", "type"):
        bundle = _load(task, model_dir)
        model = bundle["pipeline"]
        probabilities = model.predict_proba([value])[0]
        index = int(probabilities.argmax())
        outputs[task] = {
            "label": str(model.classes_[index]),
            "confidence": float(probabilities[index]),
            "probabilities": {str(label): float(prob) for label, prob in zip(model.classes_, probabilities)},
        }
    return outputs


def classify_ticket(text: str) -> dict:
    try:
        prediction = predict_ticket(text)
        confidence = min(prediction[k]["confidence"] for k in ("priority", "type", "queue"))
        return {
            "category": prediction["type"]["label"],
            "team": prediction["queue"]["label"],
            "priority": prediction["priority"]["label"].title(),
            "sentiment": rules_classify(text)["sentiment"],
            "confidence": confidence,
            "classification_source": "trained_multilingual_classifier",
            "model_version": "acss-tfidf-logreg-v1",
            "predictions": prediction,
        }
    except (FileNotFoundError, ImportError, ValueError, OSError):
        fallback = rules_classify(text)
        return {**fallback, "classification_source": "rules_fallback", "model_version": "none", "predictions": {}}
