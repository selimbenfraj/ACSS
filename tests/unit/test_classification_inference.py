from dataclasses import dataclass

import pytest

from ai_engine.classification.inference import (
    ClassificationInferenceService,
    InferenceInputError,
    ModelLoadingError,
    ModelResolutionError,
    ModelSelection,
    PredictionError,
)
from ai_engine.classification.predict import load_classifier, save_classifier
from ai_engine.classification.preprocessing import ClassificationEstimatorConfig
from ai_engine.classification.train import train_classification_model
from scripts.synthetic_classification_baseline import MODEL_CONFIG


SYNTHETIC_TEXTS = (
    "Synthetic incident service unavailable",
    "Synthetic request access needed",
    "Synthetic problem repeated failure",
    "Synthetic change deployment planned",
    "Synthetic incident connection interrupted",
    "Synthetic request account permission",
    "Synthetic problem recurring defect",
    "Synthetic change schedule release",
)
SYNTHETIC_LABELS = (
    "Incident",
    "Request",
    "Problem",
    "Change",
    "Incident",
    "Request",
    "Problem",
    "Change",
)


@dataclass(frozen=True)
class Resolved:
    model_name: str
    version: str
    source_run_id: str
    provenance: str
    anonymizer_version: str
    model: object


@pytest.fixture
def fitted_pipeline():
    return train_classification_model(
        SYNTHETIC_TEXTS,
        SYNTHETIC_LABELS,
        ClassificationEstimatorConfig("LinearSVC", MODEL_CONFIG),
    ).model


def _service(model, *, provenance="synthetic", version="1", resolver=None, **kwargs):
    resolved = Resolved(
        model_name="synthetic-classifier",
        version=version,
        source_run_id="synthetic-run-001",
        provenance=provenance,
        anonymizer_version="1.0.0",
        model=model,
    )
    return ClassificationInferenceService(
        resolver or (lambda _selection: resolved),
        allowed_provenance={"synthetic"},
        **kwargs,
    )


def test_single_prediction_schema_metadata_and_no_input_logging(fitted_pipeline, caplog):
    secret_marker = "SYNTHETIC_PRIVATE_INPUT_MARKER"
    service = _service(fitted_pipeline)
    response = service.predict(
        ModelSelection("synthetic-classifier", version=1),
        f"Synthetic incident {secret_marker}",
    )

    assert response.prediction == "Incident"
    assert response.model_name == "synthetic-classifier"
    assert response.model_version == "1"
    assert response.source_run_id == "synthetic-run-001"
    assert response.dataset_provenance == "synthetic"
    assert response.anonymizer_version == "1.0.0"
    assert secret_marker not in caplog.text
    assert secret_marker not in repr(response)


def test_batch_preserves_order_matches_single_and_validates_before_resolution(
    fitted_pipeline,
):
    calls = []
    base = _service(fitted_pipeline)
    resolved = base._resolver(None)

    def resolver(selection):
        calls.append(selection)
        return resolved

    service = _service(fitted_pipeline, resolver=resolver)
    selection = ModelSelection("synthetic-classifier", alias="candidate")
    texts = [SYNTHETIC_TEXTS[3], SYNTHETIC_TEXTS[0], SYNTHETIC_TEXTS[2]]
    batch = service.predict_batch(selection, texts)
    singles = tuple(service.predict(selection, text).prediction for text in texts)
    assert batch.predictions == singles
    assert batch.predictions == tuple(fitted_pipeline.predict(texts))
    assert batch.model_name == "synthetic-classifier"
    assert batch.model_version == "1"
    assert batch.source_run_id == "synthetic-run-001"
    assert batch.dataset_provenance == "synthetic"
    assert batch.anonymizer_version == "1.0.0"

    call_count = len(calls)
    with pytest.raises(InferenceInputError, match="batch index 1"):
        service.predict_batch(selection, [texts[0], "   ", texts[2]])
    assert len(calls) == call_count
    with pytest.raises(InferenceInputError, match="at least one item"):
        service.predict_batch(selection, [])


@pytest.mark.parametrize("text", ["", " \t\n"])
def test_empty_or_whitespace_text_is_rejected_before_resolving(fitted_pipeline, text):
    service = _service(fitted_pipeline)
    with pytest.raises(InferenceInputError, match="empty or whitespace-only"):
        service.predict(ModelSelection("synthetic-classifier", version=1), text)


def test_non_string_oversized_text_and_oversized_batch_are_rejected(fitted_pipeline):
    service = _service(fitted_pipeline, max_text_chars=20, max_batch_size=2)
    selection = ModelSelection("synthetic-classifier", version=1)
    with pytest.raises(InferenceInputError, match="must be a string"):
        service.predict(selection, 42)
    with pytest.raises(InferenceInputError, match="configured limit of 20"):
        service.predict(selection, "x" * 21)
    with pytest.raises(InferenceInputError, match="configured limit of 2"):
        service.predict_batch(selection, ["one", "two", "three"])
    with pytest.raises(InferenceInputError, match="sequence of strings"):
        service.predict_batch(selection, "not-a-batch")


def test_model_selection_requires_one_explicit_version_or_alias():
    for kwargs in ({}, {"version": 1, "alias": "candidate"}, {"version": 0}, {"alias": " "}):
        with pytest.raises(InferenceInputError):
            ModelSelection("synthetic-classifier", **kwargs)
    assert ModelSelection("synthetic-classifier", version="01").version == "1"


def test_resolver_cannot_substitute_a_different_requested_model(fitted_pipeline):
    substituted = _service(
        fitted_pipeline,
        resolver=lambda _selection: Resolved(
            "other-model", "2", "run", "synthetic", "1.0.0", fitted_pipeline
        ),
    )
    with pytest.raises(ModelResolutionError, match="different model name"):
        substituted.predict(
            ModelSelection("synthetic-classifier", version=1), "synthetic text"
        )

    wrong_version = _service(
        fitted_pipeline,
        resolver=lambda _selection: Resolved(
            "synthetic-classifier", "2", "run", "synthetic", "1.0.0", fitted_pipeline
        ),
    )
    with pytest.raises(ModelResolutionError, match="different model version"):
        wrong_version.predict(
            ModelSelection("synthetic-classifier", version=1), "synthetic text"
        )


def test_provenance_and_anonymizer_version_are_enforced(fitted_pipeline):
    unsupported = _service(
        fitted_pipeline,
        resolver=lambda _selection: Resolved(
            "model", "1", "run", "unknown", "1.0.0", fitted_pipeline
        ),
    )
    with pytest.raises(ModelResolutionError, match="provenance is not allowed"):
        unsupported.predict(ModelSelection("model", version=1), "synthetic text")

    missing_version = _service(
        fitted_pipeline,
        resolver=lambda _selection: Resolved(
            "model", "1", "run", "synthetic", "", fitted_pipeline
        ),
    )
    with pytest.raises(ModelLoadingError, match="missing or incompatible"):
        missing_version.predict(ModelSelection("model", version=1), "synthetic text")

    wrong_pipeline_version = _service(
        fitted_pipeline,
        resolver=lambda _selection: Resolved(
            "model", "1", "run", "synthetic", "1.0.0", fitted_pipeline
        ),
        expected_anonymizer_version="2.0.0",
    )
    with pytest.raises(ModelLoadingError, match="incompatible"):
        wrong_pipeline_version.predict(
            ModelSelection("model", version=1), "synthetic text"
        )


def test_resolution_and_prediction_errors_are_distinct_and_do_not_expose_text(
    fitted_pipeline, caplog
):
    marker = "PRIVATE_SYNTHETIC_ERROR_MARKER"

    def failed_resolution(_selection):
        raise ModelResolutionError("generic resolution issue")

    with pytest.raises(ModelResolutionError, match="generic resolution issue"):
        _service(fitted_pipeline, resolver=failed_resolution).predict(
            ModelSelection("model", version=1), marker
        )

    def failed_load(_selection):
        raise ModelLoadingError("generic loader issue")

    with pytest.raises(ModelLoadingError, match="generic loader issue"):
        _service(fitted_pipeline, resolver=failed_load).predict(
            ModelSelection("model", version=1), marker
        )

    original_predict = fitted_pipeline.predict

    def fail_prediction(_texts):
        raise RuntimeError(f"failure included {marker}")

    fitted_pipeline.predict = fail_prediction
    with pytest.raises(PredictionError) as error:
        _service(fitted_pipeline).predict(
            ModelSelection("synthetic-classifier", version=1), marker
        )
    assert marker not in str(error.value)
    assert marker not in caplog.text
    fitted_pipeline.predict = original_predict


def test_serialized_pipeline_keeps_inference_predictions(fitted_pipeline, tmp_path):
    path = save_classifier(fitted_pipeline, tmp_path / "classifier.joblib")
    reloaded = load_classifier(path)
    service_before = _service(fitted_pipeline)
    service_after = _service(reloaded)
    selection = ModelSelection("synthetic-classifier", version=1)
    texts = list(SYNTHETIC_TEXTS[:3])
    assert service_before.predict_batch(selection, texts).predictions == (
        service_after.predict_batch(selection, texts).predictions
    )
