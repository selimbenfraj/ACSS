"""Unit tests for Chapter 47 inference lifecycle and hardening helpers."""

from __future__ import annotations

import hashlib
import threading
import time

import pytest

from ai_engine.classification.inference import ModelResolutionError
from backend.app.monitoring.metrics import MetricsCollector
from backend.app.services.classification_service import (
    ClassificationInputError,
    ClassificationService,
    ClassifierMetadata,
    ClassifierOutput,
    InvalidClassifierOutput,
)
from backend.app.services.inference_lifecycle import (
    InferenceLifecycleError,
    ManagedClassificationService,
)
from mlops.mlflow.serving import check_dependency_compatibility, verify_artifact_integrity


def _metadata(version: str = "1") -> ClassifierMetadata:
    return ClassifierMetadata(
        model_name="synthetic-model",
        model_version=version,
        model_family="Synthetic",
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        artifact_source="development",
        confidence_method="test_probability",
        confidence_calibrated=False,
        development_only=True,
    )


class _Classifier:
    def __init__(self, version: str = "1", *, blocker: threading.Event | None = None) -> None:
        self.metadata = _metadata(version)
        self.blocker = blocker
        self.calls = 0

    def predict(self, text: str) -> ClassifierOutput:
        self.calls += 1
        if self.blocker is not None:
            self.blocker.wait(timeout=2.0)
        return ClassifierOutput("Request", 0.875)


def _factory(versions: list[str]) -> tuple[object, list[str]]:
    created: list[str] = []

    def build() -> ClassificationService:
        version = versions[len(created)] if len(created) < len(versions) else versions[-1]
        created.append(version)
        return ClassificationService(_Classifier(version=version))

    return build, created


def test_initialize_is_once_and_inference_is_valid() -> None:
    factory, created = _factory(["1"])
    manager = ManagedClassificationService(factory)

    results: list[str] = []
    threads = [
        threading.Thread(target=lambda: results.append(manager.initialize().model_version))
        for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2.0)

    assert created == ["1"]
    assert set(results) == {"1"}
    assert manager.classify("synthetic text").label == "Request"


def test_concurrent_inference_is_not_serialized() -> None:
    blocker = threading.Event()
    classifier = _Classifier(blocker=blocker)
    service = ClassificationService(classifier)
    manager = ManagedClassificationService(lambda: service)
    manager.initialize()

    finished = threading.Event()

    def first() -> None:
        manager.classify("synthetic first")
        finished.set()

    def second() -> None:
        manager.classify("synthetic second")

    one = threading.Thread(target=first)
    two = threading.Thread(target=second)
    one.start()
    time.sleep(0.02)
    two.start()
    # Both adapters are entered while the first prediction is still blocked.
    deadline = time.monotonic() + 1.0
    while classifier.calls < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert classifier.calls == 2
    assert not finished.is_set()
    blocker.set()
    one.join(timeout=2.0)
    two.join(timeout=2.0)
    assert classifier.calls == 2


def test_reload_keeps_exact_version_unless_explicitly_allowed() -> None:
    factory, _ = _factory(["1", "2", "2"])
    manager = ManagedClassificationService(factory)
    manager.initialize()

    with pytest.raises(InferenceLifecycleError, match="version changed"):
        manager.reload()
    assert manager.current().model_version == "1"

    snapshot = manager.reload(allow_version_change=True)
    assert snapshot.model_version == "2"
    assert snapshot.generation == 2


def test_failed_reload_keeps_the_previous_generation() -> None:
    factory, _ = _factory(["1"])
    manager = ManagedClassificationService(factory)
    manager.initialize()

    def failing() -> ClassificationService:
        raise ModelResolutionError("champion unavailable")

    manager._factory = failing  # type: ignore[assignment]
    with pytest.raises(ModelResolutionError):
        manager.reload()
    assert manager.current().generation == 1
    assert manager.classify("still works").label == "Request"


def test_missing_champion_fails_closed() -> None:
    def failing() -> ClassificationService:
        raise ModelResolutionError("champion unavailable")

    manager = ManagedClassificationService(failing)
    with pytest.raises(ModelResolutionError):
        manager.initialize()
    with pytest.raises(InferenceLifecycleError, match="not initialized"):
        manager.current()


def test_pinned_identity_rejects_a_different_version() -> None:
    factory, _ = _factory(["2"])
    manager = ManagedClassificationService(factory, pinned_version="1")
    with pytest.raises(InferenceLifecycleError, match="pinned"):
        manager.initialize()


def test_control_characters_and_empty_text_are_rejected() -> None:
    service = ClassificationService(_Classifier())
    for text in ("", " \t\n", "abc\x00def", "abc\x1fdef", "abc\x7fdef"):
        with pytest.raises(ClassificationInputError):
            service.classify(text)


def test_invalid_prediction_response_is_rejected() -> None:
    class BadClassifier(_Classifier):
        def predict(self, text: str) -> ClassifierOutput:
            return ClassifierOutput("Unknown", 0.5)

    with pytest.raises(InvalidClassifierOutput):
        ClassificationService(BadClassifier()).classify("valid")


def test_artifact_hash_verification(tmp_path) -> None:
    artifact = tmp_path / "model.skops"
    artifact.write_bytes(b"synthetic artifact")
    digest = hashlib.sha256(b"synthetic artifact").hexdigest()

    verify_artifact_integrity(tmp_path, digest)
    with pytest.raises(Exception, match="does not match"):
        verify_artifact_integrity(tmp_path, "0" * 64)
    with pytest.raises(Exception, match="invalid"):
        verify_artifact_integrity(tmp_path, "not-a-hash")
    with pytest.raises(Exception, match="missing"):
        verify_artifact_integrity(tmp_path / "empty", digest)


def test_dependency_compatibility_checks() -> None:
    tags = {
        "acss.runtime.python": "3.11.18",
        "acss.runtime.sklearn": "1.7.2",
        "acss.runtime.skops": "0.16.0",
    }
    check_dependency_compatibility(tags, {"python": "3.11.18"})
    with pytest.raises(Exception, match="does not match"):
        check_dependency_compatibility(tags, {"scikit-learn": "1.5.0"})
    with pytest.raises(Exception, match="no recorded version"):
        check_dependency_compatibility({}, {"python": "3.11.18"})
    with pytest.raises(Exception, match="Unsupported dependency"):
        check_dependency_compatibility(tags, {"unknown": "1"})


def test_confidence_histogram_is_aggregate_only() -> None:
    collector = MetricsCollector()
    assert collector.record_confidence(0.4) == "0.0-0.5"
    assert collector.record_confidence(0.6) == "0.5-0.75"
    assert collector.record_confidence(0.8) == "0.75-0.9"
    assert collector.record_confidence(0.95) == "0.9-1.0"
    assert collector.record_confidence(float("nan")) is None
    snapshot = collector.snapshot()
    assert snapshot["confidence_histogram"] == {
        "0.0-0.5": 1,
        "0.5-0.75": 1,
        "0.75-0.9": 1,
        "0.9-1.0": 1,
    }
    assert "text" not in snapshot
