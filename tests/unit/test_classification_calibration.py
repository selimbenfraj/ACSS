from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import skops.io as sio
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from ai_engine.classification import calibration
from ai_engine.classification.pii import PIIAnonymizer
from ai_engine.classification.splitting import (
    CodeProvenance,
    SplitConfig,
    generate_classification_splits,
    write_split_generation,
)


def _synthetic_texts() -> tuple[list[str], list[str]]:
    labels = ("Change", "Incident", "Problem", "Request")
    texts, targets = [], []
    for label in labels:
        for index in range(12):
            texts.append(f"{label.lower()} synthetic categoryword{index % 3} sample{index}")
            targets.append(label)
    return texts, targets


def test_chapter33_calibration_wraps_full_chapter28_preprocessing():
    estimator = calibration.build_chapter33_estimator()
    assert isinstance(estimator, CalibratedClassifierCV)
    assert estimator.method == "sigmoid"
    assert estimator.ensemble is False
    assert estimator.cv.n_splits == 5
    assert estimator.cv.random_state == 42
    assert tuple(estimator.estimator.named_steps) == ("pii", "features", "classifier")
    assert isinstance(estimator.estimator.named_steps["features"], FeatureUnion)
    assert isinstance(estimator.estimator.named_steps["pii"], PIIAnonymizer)
    assert isinstance(estimator.estimator.named_steps["classifier"], LinearSVC)


def test_calibration_fits_preprocessing_inside_every_oof_fold(monkeypatch):
    texts, labels = _synthetic_texts()
    fit_sizes: list[int] = []
    original_fit = FeatureUnion.fit_transform

    def recording_fit(self, X, y=None, **params):
        fit_sizes.append(len(X))
        return original_fit(self, X, y, **params)

    monkeypatch.setattr(FeatureUnion, "fit_transform", recording_fit)
    model = CalibratedClassifierCV(
        estimator=Pipeline([
            ("pii", PIIAnonymizer()),
            ("features", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2))),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
            ])),
            ("classifier", LinearSVC(class_weight="balanced", random_state=42)),
        ]),
        method="sigmoid",
        cv=calibration.build_chapter33_estimator().cv,
        ensemble=False,
    )
    model.fit(texts, labels)
    assert len(fit_sizes) == 6  # five OOF folds, then one full train fit
    assert fit_sizes.count(48) == 1
    assert sum(size < 48 for size in fit_sizes) == 5
    probabilities = model.predict_proba(texts)
    assert tuple(model.classes_) == ("Change", "Incident", "Problem", "Request")
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)


def test_skops_roundtrip_trusts_only_pii_anonymizer(tmp_path):
    from ai_engine.classification.calibration import CALIBRATED_SKOPS_TRUSTED_TYPES

    texts, labels = _synthetic_texts()
    model = calibration.build_chapter33_estimator().fit(texts, labels)
    probe = ["synthetic incident example", "synthetic request example"]
    before = model.predict_proba(probe)
    artifact = tmp_path / "calibrated.skops"
    sio.dump(model, artifact)
    assert sio.get_untrusted_types(file=artifact) == sorted(CALIBRATED_SKOPS_TRUSTED_TYPES)
    restored = sio.load(artifact, trusted=list(CALIBRATED_SKOPS_TRUSTED_TYPES))
    assert np.allclose(before, restored.predict_proba(probe), rtol=0.0, atol=1e-12)


def test_calibrated_model_mlflow_registry_roundtrip_isolated_sqlite(tmp_path, monkeypatch):
    import mlflow
    from mlflow import MlflowClient

    from ai_engine.classification.calibration import (
        CALIBRATED_SKOPS_TRUSTED_TYPES,
        CALIBRATION_METHOD,
        CALIBRATION_SEED,
    )
    from mlops.mlflow.serving import (
        _CALIBRATED_PREPROCESSING_CONTRACT,
        resolve_classification_model,
    )
    from mlops.mlflow.tracking import log_sklearn_model, start_experiment_run

    texts, labels = _synthetic_texts()
    model = calibration.build_chapter33_estimator().fit(texts, labels)
    store = tmp_path / "mlflow-isolated"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(store / 'mlflow.db').as_posix()}")
    monkeypatch.setenv("ACSS_MLFLOW_LOCAL_STORE", str(store))
    monkeypatch.setenv("MLFLOW_EXPERIMENT_AUTO_TRIAGE", "chapter33-calibration-test")
    tags = {
        "acss.component": "classification",
        "acss.task": "multilingual_type",
        "acss.run.kind": "training",
        "acss.dataset.provenance": "synthetic",
        "acss.dataset.version": "synthetic-v1",
        "acss.model.family": "LinearSVC",
        "acss.anonymizer.version": "1.0.0",
        "acss.preprocessing.contract": _CALIBRATED_PREPROCESSING_CONTRACT,
        "acss.label.contract": '["Change","Incident","Problem","Request"]',
        "acss.confidence.method": "predict_proba:max_class_probability",
        "acss.confidence.calibrated": "true",
        "acss.confidence.calibration_reference": "train-only:synthetic-test",
        "acss.confidence.calibration.method": CALIBRATION_METHOD,
        "acss.confidence.calibration.strategy": (
            f"stratified_kfold_oof:5:seed{CALIBRATION_SEED}:train_only"
        ),
        "acss.confidence.calibration.empirical_status": (
            "quality_not_certified_validation_diagnostic_only"
        ),
        "acss.code.version": "test-only",
        "acss.code.state": "dirty",
    }
    with start_experiment_run("auto_triage", run_name="synthetic-calibration-roundtrip", tags=tags) as run:
        run_id = run.info.run_id
        log_sklearn_model(
            model,
            serialization_format="skops",
            skops_trusted_types=list(CALIBRATED_SKOPS_TRUSTED_TYPES),
        )
    model_name = "acss-test-calibrated-model"
    mlflow.register_model(f"runs:/{run_id}/model", model_name, await_registration_for=60)
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    assert len(versions) == 1
    for key, value in tags.items():
        client.set_model_version_tag(model_name, versions[0].version, key, value)
    resolved = resolve_classification_model(
        model_name, version=versions[0].version, allow_synthetic=True
    )
    probe = ["synthetic incident test", "synthetic request test"]
    assert np.allclose(model.predict_proba(probe), resolved.model.predict_proba(probe), atol=1e-12)
    assert not client.get_model_version(model_name, versions[0].version).aliases


def _generated_fixture(directory, *, monkeypatch):
    labels = ("Change", "Incident", "Problem", "Request")
    frame = pd.DataFrame([
        {
            "ticket_id": f"SYN-{label}-{index}",
            "ticket_text": f"synthetic {label.lower()} categoryword{index} example",
            "type": label,
        }
        for label in labels
        for index in range(10)
    ])
    code = CodeProvenance(
        code_version="test", code_state="clean", working_tree_fingerprint="sha256:" + "0" * 64,
        fingerprint_complete=True, fingerprint_scope="test", untracked_source_files_included=0,
        fingerprint_status="complete",
    )
    generated = generate_classification_splits(
        frame,
        config=SplitConfig(random_seed=42),
        dataset_name=calibration.DATASET_NAME,
        dataset_source=calibration.DATASET_SOURCE,
        dataset_version=calibration.DATASET_VERSION,
        code_provenance=code,
    )
    write_split_generation(generated, directory, allow_repository_output=True)
    monkeypatch.setattr(calibration, "EXPECTED_TRAIN_ROWS", 28)
    monkeypatch.setattr(calibration, "EXPECTED_VALIDATION_ROWS", 6)
    monkeypatch.setattr(calibration, "EXPECTED_TEST_ROWS", 6)
    return directory


def test_train_partition_loader_never_reads_test_csv(tmp_path, monkeypatch):
    directory = _generated_fixture(tmp_path / "splits", monkeypatch=monkeypatch)
    original_read_bytes = type(directory).read_bytes

    def guarded_read_bytes(path):
        if path.name == "test.csv":
            raise AssertionError("test partition must remain unopened before model freeze")
        return original_read_bytes(path)

    monkeypatch.setattr(type(directory), "read_bytes", guarded_read_bytes)
    loaded = calibration.load_verified_chapter33_partition(directory, "train")
    assert loaded.name == "train"
    assert len(loaded.data.texts) == 28
    with pytest.raises(ValueError, match="train or validation only"):
        calibration.load_verified_chapter33_partition(directory, "test")


def test_training_partition_loader_rejects_manifest_hash_mismatch(tmp_path, monkeypatch):
    directory = _generated_fixture(tmp_path / "splits", monkeypatch=monkeypatch)
    train_file = directory / "train.csv"
    train_file.write_bytes(train_file.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="hash does not match"):
        calibration.load_verified_chapter33_partition(directory, "train")
