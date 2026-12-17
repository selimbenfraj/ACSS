"""Framework-independent classification service used by the inference API."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol


SUPPORTED_LABELS = frozenset({"Incident", "Request", "Problem", "Change"})
MAX_TEXT_CHARS = 10_000


class ClassificationInputError(ValueError):
    """The request text is invalid."""


class ClassifierExecutionError(RuntimeError):
    """The injected classifier failed without exposing its input or exception."""


class InvalidClassifierOutput(RuntimeError):
    """The classifier returned a label or confidence outside the contract."""


@dataclass(frozen=True)
class ClassifierOutput:
    """One predicted label and its estimated class probability."""

    label: str
    confidence: float


@dataclass(frozen=True)
class ClassifierMetadata:
    """Internal model provenance and confidence semantics; not part of HTTP JSON."""

    model_name: str
    model_version: str
    model_family: str
    dataset_provenance: str
    dataset_version: str | None
    artifact_source: str
    confidence_method: str
    confidence_calibrated: bool | None
    development_only: bool = False
    source_run_id: str | None = None
    anonymizer_version: str | None = None
    calibration_reference: str | None = None
    release_status: str = "unverified"

    def __post_init__(self) -> None:
        required = (
            self.model_name,
            self.model_version,
            self.model_family,
            self.dataset_provenance,
            self.artifact_source,
            self.confidence_method,
        )
        if any(not isinstance(value, str) or not value.strip() for value in required):
            raise ValueError("Classifier metadata must contain non-empty identity and provenance fields")
        if self.artifact_source not in {"development", "local", "mlflow"}:
            raise ValueError("artifact_source must be development, local, or mlflow")
        if self.confidence_calibrated is not None and not isinstance(
            self.confidence_calibrated, bool
        ):
            raise ValueError("confidence_calibrated must be a boolean or None")
        if not isinstance(self.development_only, bool):
            raise ValueError("development_only must be a boolean")
        if self.release_status not in {
            "unverified", "development_only", "development_candidate",
            "production_approved",
        }:
            raise ValueError("release_status is not supported")
        optional_fields = (
            self.dataset_version,
            self.source_run_id,
            self.anonymizer_version,
            self.calibration_reference,
        )
        if any(
            value is not None and (not isinstance(value, str) or not value.strip())
            for value in optional_fields
        ):
            raise ValueError("Optional classifier metadata fields must be non-empty strings")


@dataclass(frozen=True)
class ClassificationResult:
    label: str
    confidence: float
    model_name: str
    model_version: str
    model_metadata: ClassifierMetadata


class Classifier(Protocol):
    """Small adapter interface; implementations must not log input text."""

    metadata: ClassifierMetadata

    def predict(self, text: str) -> ClassifierOutput: ...


class ClassificationService:
    """Validate classifier output and return a stable API-independent result."""

    def __init__(self, classifier: Classifier) -> None:
        self._classifier = classifier
        if not isinstance(getattr(classifier, "metadata", None), ClassifierMetadata):
            raise TypeError("classifier must provide validated ClassifierMetadata")

    @property
    def metadata(self) -> ClassifierMetadata:
        """Safe identity/provenance metadata for readiness and structured logs."""
        return self._classifier.metadata

    def classify(self, text: object) -> ClassificationResult:
        if not isinstance(text, str):
            raise ClassificationInputError("text must be a string")
        if not text.strip():
            raise ClassificationInputError("text must not be empty or whitespace-only")
        if any(ord(character) < 32 and character not in "\t\n\r" for character in text) or "\x7f" in text:
            raise ClassificationInputError("text contains unsupported control characters")
        if len(text) > MAX_TEXT_CHARS:
            raise ClassificationInputError(
                f"text exceeds the provisional limit of {MAX_TEXT_CHARS} characters"
            )

        try:
            output = self._classifier.predict(text)
        except InvalidClassifierOutput:
            raise
        except Exception:
            raise ClassifierExecutionError("The classifier could not produce a prediction") from None

        if not isinstance(output, ClassifierOutput):
            raise InvalidClassifierOutput("Classifier returned an invalid response")
        if not isinstance(output.label, str) or output.label not in SUPPORTED_LABELS:
            raise InvalidClassifierOutput("Classifier returned an unsupported label")
        confidence = output.confidence
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0
        ):
            raise InvalidClassifierOutput("Classifier returned an invalid confidence")

        metadata = self._classifier.metadata
        return ClassificationResult(
            label=output.label,
            confidence=float(confidence),
            model_name=metadata.model_name,
            model_version=metadata.model_version,
            model_metadata=metadata,
        )
