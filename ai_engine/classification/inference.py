"""Framework-independent request and response contract for classification."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from sklearn.pipeline import Pipeline

from ai_engine.classification.pii.anonymizer import ANONYMIZER_VERSION, PIIAnonymizer


# Provisional resource guards. Deployment owners must confirm these before an API
# adopts them as production policy.
DEFAULT_MAX_TEXT_CHARS = 10_000
DEFAULT_MAX_BATCH_SIZE = 128


class InferenceInputError(ValueError):
    """The supplied request does not satisfy the inference input contract."""


class ModelResolutionError(RuntimeError):
    """A requested model version or alias could not be resolved safely."""


class ModelLoadingError(ModelResolutionError):
    """A resolved model could not be loaded or is incompatible with inference."""


class PredictionError(RuntimeError):
    """Inference failed after successful validation and model resolution."""


@dataclass(frozen=True)
class ModelSelection:
    """Explicit Registry identity; exactly one version or alias is required."""

    model_name: str
    version: int | str | None = None
    alias: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise InferenceInputError("model_name must be a non-empty string")
        if (self.version is None) == (self.alias is None):
            raise InferenceInputError("Specify exactly one of version or alias")
        if self.version is not None and (
            isinstance(self.version, bool) or not str(self.version).isdigit()
            or int(self.version) < 1
        ):
            raise InferenceInputError("version must be a positive integer")
        if self.version is not None:
            object.__setattr__(self, "version", str(int(self.version)))
        if self.alias is not None and (
            not isinstance(self.alias, str) or not self.alias.strip()
        ):
            raise InferenceInputError("alias must be a non-empty string")


@runtime_checkable
class ResolvedModel(Protocol):
    """Structural interface required from any backend-specific model resolver."""

    model_name: str
    version: str
    source_run_id: str
    provenance: str
    anonymizer_version: str
    model: Pipeline


class ModelResolver(Protocol):
    """Backend adapter that resolves exactly the supplied model selection."""

    def __call__(self, selection: ModelSelection) -> ResolvedModel: ...


@dataclass(frozen=True)
class PredictionResponse:
    prediction: str
    model_name: str
    model_version: str
    source_run_id: str
    dataset_provenance: str
    anonymizer_version: str


@dataclass(frozen=True)
class BatchPredictionResponse:
    predictions: tuple[str, ...]
    model_name: str
    model_version: str
    source_run_id: str
    dataset_provenance: str
    anonymizer_version: str


class ClassificationInferenceService:
    """Validate inputs, resolve one model explicitly, and return safe metadata.

    The resolver is injected, so request handling has no dependency on MLflow,
    FastAPI, Flask, or another serving framework. Provenance must be explicitly
    allowlisted by the caller. Text and prediction payloads are never logged.
    """

    def __init__(
        self,
        resolver: ModelResolver | Callable[[ModelSelection], ResolvedModel],
        *,
        allowed_provenance: set[str] | frozenset[str],
        expected_anonymizer_version: str = ANONYMIZER_VERSION,
        max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    ) -> None:
        if not callable(resolver):
            raise TypeError("resolver must be callable")
        if not isinstance(allowed_provenance, (set, frozenset)) or not allowed_provenance or any(
            not isinstance(value, str) or not value.strip()
            for value in allowed_provenance
        ):
            raise ValueError("allowed_provenance must contain explicit non-empty values")
        if not isinstance(expected_anonymizer_version, str) or not expected_anonymizer_version:
            raise ValueError("expected_anonymizer_version must be non-empty")
        for name, value in (
            ("max_text_chars", max_text_chars),
            ("max_batch_size", max_batch_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self._resolver = resolver
        self._allowed_provenance = frozenset(allowed_provenance)
        self._expected_anonymizer_version = expected_anonymizer_version
        self._max_text_chars = max_text_chars
        self._max_batch_size = max_batch_size

    def predict(self, selection: ModelSelection, text: str) -> PredictionResponse:
        """Predict one label after validating the complete request."""
        self._validate_text(text)
        resolved = self._resolve(selection)
        try:
            label = str(resolved.model.predict([text])[0])
        except Exception:
            raise PredictionError("Classification inference failed") from None
        return self._response(label, resolved)

    def predict_batch(
        self, selection: ModelSelection, texts: Sequence[str]
    ) -> BatchPredictionResponse:
        """Predict a non-empty batch; invalid items reject the whole batch."""
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise InferenceInputError("texts must be a sequence of strings")
        if not texts:
            raise InferenceInputError("texts must contain at least one item")
        if len(texts) > self._max_batch_size:
            raise InferenceInputError(
                f"batch exceeds the configured limit of {self._max_batch_size} items"
            )
        for index, text in enumerate(texts):
            try:
                self._validate_text(text)
            except InferenceInputError as exc:
                raise InferenceInputError(f"invalid text at batch index {index}: {exc}") from None

        resolved = self._resolve(selection)
        try:
            predictions = tuple(str(label) for label in resolved.model.predict(list(texts)))
        except Exception:
            raise PredictionError("Batch classification inference failed") from None
        if len(predictions) != len(texts):
            raise PredictionError("Classifier returned an unexpected number of predictions")
        return BatchPredictionResponse(
            predictions=predictions,
            model_name=resolved.model_name,
            model_version=str(resolved.version),
            source_run_id=resolved.source_run_id,
            dataset_provenance=resolved.provenance,
            anonymizer_version=resolved.anonymizer_version,
        )

    def _validate_text(self, text: object) -> None:
        if not isinstance(text, str):
            raise InferenceInputError("text must be a string")
        if not text.strip():
            raise InferenceInputError("text must not be empty or whitespace-only")
        if len(text) > self._max_text_chars:
            raise InferenceInputError(
                f"text exceeds the configured limit of {self._max_text_chars} characters"
            )

    def _resolve(self, selection: ModelSelection) -> ResolvedModel:
        if not isinstance(selection, ModelSelection):
            raise InferenceInputError("selection must be a ModelSelection")
        try:
            resolved = self._resolver(selection)
        except ModelLoadingError:
            raise
        except ModelResolutionError:
            raise
        except Exception:
            raise ModelResolutionError("Requested model could not be resolved") from None

        if not isinstance(resolved, ResolvedModel):
            raise ModelResolutionError("Resolver returned incomplete model metadata")
        if resolved.model_name != selection.model_name:
            raise ModelResolutionError("Resolver returned a different model name")
        if selection.version is not None and str(resolved.version) != str(selection.version):
            raise ModelResolutionError("Resolver returned a different model version")
        if resolved.provenance not in self._allowed_provenance:
            raise ModelResolutionError("Model provenance is not allowed for inference")
        if resolved.anonymizer_version != self._expected_anonymizer_version:
            raise ModelLoadingError("Model anonymizer version is missing or incompatible")
        if (
            not isinstance(resolved.model, Pipeline)
            or "pii" not in resolved.model.named_steps
            or not isinstance(resolved.model.named_steps["pii"], PIIAnonymizer)
        ):
            raise ModelLoadingError("Resolved artifact is not a compatible classification pipeline")
        if resolved.model.named_steps["pii"].version != self._expected_anonymizer_version:
            raise ModelLoadingError("Loaded pipeline anonymizer version is incompatible")
        if not all(
            isinstance(value, str) and value
            for value in (resolved.model_name, resolved.version, resolved.source_run_id)
        ):
            raise ModelResolutionError("Resolved model is missing required provenance metadata")
        return resolved

    @staticmethod
    def _response(label: str, resolved: ResolvedModel) -> PredictionResponse:
        return PredictionResponse(
            prediction=label,
            model_name=resolved.model_name,
            model_version=str(resolved.version),
            source_run_id=resolved.source_run_id,
            dataset_provenance=resolved.provenance,
            anonymizer_version=resolved.anonymizer_version,
        )
