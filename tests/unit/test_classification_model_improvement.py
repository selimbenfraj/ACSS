from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from ai_engine.classification.data import TextClassificationSplit
from ai_engine.classification.model_improvement import (
    build_improvement_candidates,
    select_improvement_candidate,
)


def test_controlled_candidate_set_covers_planned_experiments() -> None:
    candidates = build_improvement_candidates()
    assert len(candidates) == 8
    assert candidates["baseline_word_balanced"].configuration["class_weight"] == "balanced"
    assert candidates["class_weight_none"].configuration["class_weight"] is None
    assert candidates["word_max_features_25000"].configuration["max_features"] == 25_000
    assert candidates["word_min_df_3"].configuration["min_df"] == 3
    assert candidates["linear_svc_c_0_1"].configuration["C"] == 0.1
    assert candidates["linear_svc_c_10"].configuration["C"] == 10.0
    assert isinstance(candidates["char_only_3_5"].model.named_steps["features"], TfidfVectorizer)
    combined = candidates["word_char_3_5"].model.named_steps["features"]
    assert isinstance(combined, FeatureUnion)
    assert [name for name, _ in combined.transformer_list] == ["word", "char"]


def test_word_character_pipeline_fits_features_on_train_only() -> None:
    candidate = build_improvement_candidates()["word_char_3_5"]
    train = TextClassificationSplit(
        (
            "network incident outage alpha",
            "network incident failure beta",
            "account request access gamma",
            "account request permission delta",
            "database problem recurring epsilon",
            "database problem defect zeta",
            "release change deployment eta",
            "release change maintenance theta",
        ),
        ("Incident", "Incident", "Request", "Request", "Problem", "Problem", "Change", "Change"),
    )
    candidate.model.fit(list(train.texts), list(train.labels))
    feature_union = candidate.model.named_steps["features"]
    word_vocabulary = feature_union.transformer_list[0][1].vocabulary_
    char_vocabulary = feature_union.transformer_list[1][1].vocabulary_

    assert "validationexclusiveword" not in word_vocabulary
    assert not any("validationexclusiveword" in token for token in char_vocabulary)


def test_selection_uses_macro_f1_then_accuracy_then_candidate_order() -> None:
    names = tuple(build_improvement_candidates())
    metrics = {name: {"f1_macro": 0.5, "accuracy": 0.6} for name in names}
    metrics[names[1]] = {"f1_macro": 0.6, "accuracy": 0.6}
    metrics[names[2]] = {"f1_macro": 0.6, "accuracy": 0.7}
    assert select_improvement_candidate(metrics) == names[2]
