from app.services.classification import classify_ticket


def test_trained_classifier_returns_all_three_tasks():
    result = classify_ticket("The customer reports a database outage and requests urgent technical assistance.")
    assert result["classification_source"] == "trained_multilingual_classifier"
    assert result["model_version"] == "acss-tfidf-logreg-v1"
    assert result["category"]
    assert result["team"]
    assert result["priority"] in {"Low", "Medium", "High"}
    assert 0.0 <= result["confidence"] <= 1.0


def test_classifier_falls_back_when_model_artifacts_are_missing(monkeypatch, tmp_path):
    from app.config import settings
    from app.services import classification

    monkeypatch.setattr(settings, "model_dir", str(tmp_path))
    classification._load.cache_clear()
    result = classify_ticket("Cannot access my account and need help urgently.")
    assert result["classification_source"] == "rules_fallback"
    assert result["model_version"] == "none"
    classification._load.cache_clear()
