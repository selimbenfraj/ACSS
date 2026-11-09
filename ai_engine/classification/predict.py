"""Load trained ACSS ticket models and return calibrated-class probability scores."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import joblib

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "backend" / "models"


@lru_cache(maxsize=8)
def _load(task: str, model_dir: str):
    if task not in {"priority", "queue", "type"}:
        raise ValueError(f"Unsupported classification task: {task}")
    path = Path(model_dir) / f"multilingual_{task}.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"Trained ACSS model not found: {path}")
    return joblib.load(path)


def predict_ticket(text: str, model_dir: str | Path | None = None) -> dict:
    value = (text or "").strip()
    if not value:
        raise ValueError("Ticket text must not be empty")
    root = str(Path(model_dir or os.getenv("ACSS_MODEL_DIR") or DEFAULT_MODEL_DIR).resolve())
    outputs = {}
    for task in ("priority", "queue", "type"):
        bundle = _load(task, root)
        model = bundle["pipeline"]
        probabilities = model.predict_proba([value])[0]
        index = int(probabilities.argmax())
        outputs[task] = {
            "label": str(model.classes_[index]),
            "confidence": float(probabilities[index]),
            "probabilities": {str(label): float(prob) for label, prob in zip(model.classes_, probabilities)},
        }
    outputs["model_version"] = "acss-tfidf-logreg-v1"
    outputs["source"] = "trained_multilingual_classifier"
    return outputs
