from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform

import pytest
import skops.io as sio
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from ai_engine.classification.calibration import CALIBRATED_SKOPS_TRUSTED_TYPES
from ai_engine.classification.inference import ModelLoadingError
from ai_engine.classification.pii.anonymizer import PIIAnonymizer
from backend.app.services.local_candidate import LABEL_ORDER, load_chapter33_candidate


@pytest.fixture
def chapter33_bundle(tmp_path):
    labels = []
    texts = []
    for label in LABEL_ORDER:
        for index in range(10):
            texts.append(f"synthetic {label.lower()} topic{index % 3} case{index}")
            labels.append(label)
    estimator = CalibratedClassifierCV(
        estimator=Pipeline([
            ("pii", PIIAnonymizer()),
            ("features", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2))),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
            ])),
            ("classifier", LinearSVC(class_weight="balanced", random_state=42)),
        ]),
        method="sigmoid",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        ensemble=False,
    ).fit(texts, labels)
    artifact_path = tmp_path / "selected_pipeline.skops"
    sio.dump(estimator, artifact_path)
    digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    fingerprint = "sha256:" + "a" * 64
    freeze = {
        "chapter": 33,
        "state": "frozen_before_test_access",
        "test_accessed": False,
        "dataset_name": "multilingual-customer-support-tickets",
        "dataset_version": 8,
        "dataset_provenance": "project-owner-approved-internal-academic-experiment",
        "license_status": "UNKNOWN / UNVERIFIED",
        "redistribution_status": "NOT APPROVED",
        "label_order": list(LABEL_ORDER),
        "anonymizer_version": "1.0.0",
        "artifact": {
            "format": "skops",
            "sha256": digest,
            "explicitly_trusted_types": list(CALIBRATED_SKOPS_TRUSTED_TYPES),
            "untrusted_types": list(CALIBRATED_SKOPS_TRUSTED_TYPES),
        },
        "calibration": {
            "method": "sigmoid",
            "strategy": "stratified_kfold_oof:5:seed42:train_only",
            "fit_partition": "train_only",
            "preprocessing_inside_each_fold": True,
            "folds": 5,
            "random_seed": 42,
            "ensemble": False,
        },
        "runtime_versions": {
            "scikit-learn": importlib.metadata.version("scikit-learn"),
            "skops": importlib.metadata.version("skops"),
            "numpy": importlib.metadata.version("numpy"),
        },
        "python_version": platform.python_version(),
        "training_data_fingerprint": fingerprint,
    }
    (tmp_path / "pretest_freeze.json").write_text(json.dumps(freeze), encoding="utf-8")
    final_metrics = {
        "split": "test",
        "evaluation_count": 1,
        "selection_or_calibration_used": False,
        "metrics": {
            "labels": list(LABEL_ORDER),
            "accuracy": 0.6,
            "f1_macro": 0.6,
            "f1_weighted": 0.6,
        },
    }
    (tmp_path / "final_test_metrics.json").write_text(json.dumps(final_metrics), encoding="utf-8")
    return artifact_path, digest, estimator, texts[:3]


def test_load_candidate_verifies_hash_contract_and_predicts_deterministically(chapter33_bundle):
    path, digest, _estimator, texts = chapter33_bundle
    candidate = load_chapter33_candidate(path, expected_sha256=digest)
    first = candidate.model.predict_proba(texts)
    second = candidate.model.predict_proba(texts)

    assert candidate.model_name == "acss-classification-chapter33-calibrated-local"
    assert candidate.dataset_version == "kaggle-v8-derived-splits-v1"
    assert candidate.model.classes_.tolist() == list(LABEL_ORDER)
    assert (first == second).all()
    assert candidate.artifact_sha256 == digest


def test_candidate_hash_mismatch_fails_before_deserialization(chapter33_bundle, monkeypatch):
    path, _digest, _estimator, _texts = chapter33_bundle
    monkeypatch.setattr(sio, "load", lambda *_args, **_kwargs: pytest.fail("must reject before load"))
    with pytest.raises(ModelLoadingError, match="SHA-256"):
        load_chapter33_candidate(path, expected_sha256="0" * 64)


def test_candidate_rejects_unlisted_skops_types(chapter33_bundle, monkeypatch):
    path, digest, _estimator, _texts = chapter33_bundle
    monkeypatch.setattr(sio, "get_untrusted_types", lambda **_kwargs: ["unexpected.CustomType"])
    with pytest.raises(ModelLoadingError, match="trusted-type"):
        load_chapter33_candidate(path, expected_sha256=digest)


def test_candidate_rejects_inconsistent_test_protocol(chapter33_bundle):
    path, digest, _estimator, _texts = chapter33_bundle
    metrics = path.parent / "final_test_metrics.json"
    record = json.loads(metrics.read_text(encoding="utf-8"))
    record["evaluation_count"] = 2
    metrics.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ModelLoadingError, match="final-test evidence"):
        load_chapter33_candidate(path, expected_sha256=digest)
