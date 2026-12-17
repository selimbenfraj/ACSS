"""Thread-safe, explicit lifecycle wrapper for one inference service.

A single short lock protects construction and reload only. Inference reads an
immutable snapshot without a lock, so concurrent requests are never serialized
by the lifecycle manager.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Callable

from backend.app.services.classification_service import (
    ClassificationResult,
    ClassificationService,
)


class InferenceLifecycleError(RuntimeError):
    """The inference lifecycle is not ready or a reload was rejected."""


@dataclass(frozen=True)
class LifecycleSnapshot:
    """One immutable, fully constructed inference service generation."""

    service: ClassificationService
    generation: int
    model_name: str
    model_version: str


class ManagedClassificationService:
    """Own one active inference service and control how it is replaced."""

    def __init__(
        self,
        factory: Callable[[], ClassificationService],
        *,
        pinned_model_name: str | None = None,
        pinned_version: str | None = None,
    ) -> None:
        if not callable(factory):
            raise TypeError("factory must be callable")
        self._factory = factory
        self._pinned_model_name = pinned_model_name
        self._pinned_version = pinned_version
        self._lock = threading.Lock()
        self._snapshot: LifecycleSnapshot | None = None

    @property
    def generation(self) -> int:
        snapshot = self._snapshot
        return snapshot.generation if snapshot is not None else 0

    @property
    def snapshot(self) -> LifecycleSnapshot | None:
        """Return the current immutable snapshot without acquiring the lock."""
        return self._snapshot

    def _build_snapshot(self, generation: int) -> LifecycleSnapshot:
        service = self._factory()
        if not isinstance(service, ClassificationService):
            raise InferenceLifecycleError("factory did not produce a ClassificationService")
        metadata = service.metadata
        if self._pinned_model_name and metadata.model_name != self._pinned_model_name:
            raise InferenceLifecycleError("resolved model name differs from the pinned identity")
        if self._pinned_version and metadata.model_version != self._pinned_version:
            raise InferenceLifecycleError("resolved model version differs from the pinned identity")
        return LifecycleSnapshot(
            service=service,
            generation=generation,
            model_name=metadata.model_name,
            model_version=metadata.model_version,
        )

    def initialize(self) -> LifecycleSnapshot:
        """Construct the first generation once; concurrent calls share it."""
        with self._lock:
            if self._snapshot is not None:
                return self._snapshot
            snapshot = self._build_snapshot(1)
            self._snapshot = snapshot
            return snapshot

    def current(self) -> LifecycleSnapshot:
        """Return the active snapshot without a lock; fail closed when absent."""
        snapshot = self._snapshot
        if snapshot is None:
            raise InferenceLifecycleError("Inference lifecycle is not initialized")
        return snapshot

    @property
    def metadata(self):
        """Safe identity metadata for readiness and structured logs."""
        return self.current().service.metadata

    def classify(self, text: object) -> ClassificationResult:
        """Run inference on a snapshot; no lock is held during prediction."""
        return self.current().service.classify(text)

    def reload(self, *, allow_version_change: bool = False) -> LifecycleSnapshot:
        """Build a new generation before swapping it in; failures keep the old one."""
        with self._lock:
            previous = self._snapshot
            snapshot = self._build_snapshot(previous.generation + 1 if previous else 1)
            if previous is not None and not allow_version_change:
                if snapshot.model_name != previous.model_name:
                    raise InferenceLifecycleError("model name changed during reload")
                if snapshot.model_version != previous.model_version:
                    raise InferenceLifecycleError("model version changed during reload")
            self._snapshot = snapshot
            return snapshot
