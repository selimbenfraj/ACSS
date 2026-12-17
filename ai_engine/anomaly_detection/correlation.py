"""Lane-scoped semantic correlation and bounded DBSCAN clustering."""

from __future__ import annotations

from dataclasses import dataclass
import time
import math
from typing import Protocol, Sequence

import numpy as np

from ai_engine.classification.pii.anonymizer import PIIAnonymizer


class TicketEmbedder(Protocol):
    model_id: str
    revision: str
    dimension: int

    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class CorrelationTicket:
    ticket_id: str
    text: str
    lane: str
    service: str | None
    created_at: float


@dataclass(frozen=True)
class CorrelationResult:
    status: str
    model_id: str | None
    model_revision: str | None
    pairs: tuple[tuple[str, str, float], ...]
    clusters: tuple[tuple[str, ...], ...]
    noise: tuple[str, ...]
    latency_ms: float


def correlate_tickets(
    tickets: Sequence[CorrelationTicket], *, provider: TicketEmbedder | None,
    similarity_threshold: float = 0.82, maximum_window_seconds: float = 3600,
    maximum_candidates: int = 200, eps: float = 0.18, min_samples: int = 2,
) -> CorrelationResult:
    """Embed only supplied authorized ticket text; groups remain suggestions."""
    started = time.perf_counter()
    if not 0 <= similarity_threshold <= 1 or maximum_window_seconds <= 0 or not 0 < eps < 1:
        raise ValueError("correlation thresholds are outside supported bounds")
    if maximum_candidates < 2 or len(tickets) > maximum_candidates or not 2 <= min_samples <= maximum_candidates:
        raise ValueError("candidate set exceeds configured bounds")
    if not tickets:
        return CorrelationResult("INSUFFICIENT_DATA", None, None, (), (), (), 0.0)
    if any(not item.text.strip() or not item.ticket_id or not item.lane for item in tickets):
        raise ValueError("correlation tickets require text, identity and lane")
    if len({item.ticket_id for item in tickets}) != len(tickets):
        raise ValueError("correlation candidate identifiers must be unique")
    if any(item.lane not in {"INTERNAL_IT", "EXTERNAL_CUSTOMER"} or not math.isfinite(item.created_at) for item in tickets):
        raise ValueError("correlation candidates require a valid lane and finite event time")
    if provider is None:
        return CorrelationResult("DETECTOR_UNAVAILABLE", None, None, (), (), (), (time.perf_counter()-started)*1000)
    groups: dict[tuple[str, str | None], list[CorrelationTicket]] = {}
    for item in tickets:
        # Unknown service is unknown evidence, never a shared compatibility key.
        scope = item.service if item.service else f"UNKNOWN:{item.ticket_id}"
        groups.setdefault((item.lane, scope), []).append(item)
    pairs: list[tuple[str, str, float]] = []
    clusters: list[tuple[str, ...]] = []
    noise: list[str] = []
    for group in groups.values():
        if len(group) < 2:
            noise.extend(item.ticket_id for item in group)
            continue
        redactor = PIIAnonymizer()
        safe_texts = [redactor.anonymize_text(item.text) for item in group]
        vectors = np.asarray(provider.embed_passages(safe_texts), dtype=np.float64)
        if vectors.shape != (len(group), provider.dimension) or not np.isfinite(vectors).all():
            raise ValueError("embedding provider returned an invalid matrix")
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms == 0):
            raise ValueError("embedding provider returned a zero vector")
        vectors = vectors / norms[:, None]
        similarity = vectors @ vectors.T
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                temporal_distance = abs(group[i].created_at - group[j].created_at)
                if temporal_distance <= maximum_window_seconds and similarity[i, j] >= similarity_threshold:
                    pairs.append((group[i].ticket_id, group[j].ticket_id, float(similarity[i, j])))
        # Precomputed distances preserve both cosine semantics and the temporal
        # bound. Pairs outside the window are assigned maximum distance.
        distances = np.maximum(0.0, 1.0 - similarity)
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                if abs(group[i].created_at - group[j].created_at) > maximum_window_seconds:
                    distances[i, j] = distances[j, i] = 1.0
        np.fill_diagonal(distances, 0.0)
        from sklearn.cluster import DBSCAN
        labels = DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed").fit_predict(distances)
        # DBSCAN supplies candidates, then a bounded complete-link check blocks
        # transitive chaining: each cluster member must meet the pair threshold
        # against every other member, not merely one neighbor.
        by_label: dict[int, list[int]] = {}
        for position, label in enumerate(labels):
            if label >= 0:
                by_label.setdefault(int(label), []).append(position)
        for positions in by_label.values():
            cohesive: list[list[int]] = []
            for position in positions:
                compatible = [cluster for cluster in cohesive if all(
                    similarity[position, other] >= similarity_threshold
                    and abs(group[position].created_at - group[other].created_at) <= maximum_window_seconds
                    for other in cluster
                )]
                if compatible:
                    compatible[0].append(position)
                else:
                    cohesive.append([position])
            for cluster in cohesive:
                if len(cluster) >= min_samples:
                    clusters.append(tuple(sorted(group[position].ticket_id for position in cluster)))
                else:
                    noise.extend(group[position].ticket_id for position in cluster)
        noise.extend(group[position].ticket_id for position, label in enumerate(labels) if label < 0)
    return CorrelationResult("AVAILABLE", provider.model_id, provider.revision,
                             tuple(pairs), tuple(clusters), tuple(sorted(noise)),
                             (time.perf_counter()-started)*1000)
