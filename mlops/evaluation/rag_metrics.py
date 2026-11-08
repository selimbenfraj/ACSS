"""Retrieval metrics computed only from judged relevance and citation inputs."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def evaluate_retrieval(
    relevant_by_query: Mapping[str, set[str]],
    retrieved_by_query: Mapping[str, Sequence[str]],
    *,
    k: int,
    citation_correctness: Sequence[bool] | None = None,
    groundedness_scores: Sequence[float] | None = None,
    generation_latencies_seconds: Sequence[float] | None = None,
) -> dict[str, float]:
    """Compute Recall@K, MRR, nDCG@K; optional metrics need explicit observations."""
    if k < 1:
        raise ValueError("k must be at least 1")
    query_ids = list(relevant_by_query)
    if not query_ids:
        raise ValueError("relevant_by_query must contain at least one judged query")
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []
    for query_id in query_ids:
        relevant = relevant_by_query[query_id]
        retrieved = list(dict.fromkeys(retrieved_by_query.get(query_id, ())))[:k]
        if not relevant:
            raise ValueError(f"query {query_id!r} has no relevant document labels")
        hits = [1 if doc_id in relevant else 0 for doc_id in retrieved]
        recalls.append(sum(hits) / len(relevant))
        reciprocal_ranks.append(1 / (hits.index(1) + 1) if 1 in hits else 0.0)
        dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
        ideal_hits = min(len(relevant), k)
        idcg = sum(1 / math.log2(rank + 2) for rank in range(ideal_hits))
        ndcgs.append(dcg / idcg if idcg else 0.0)

    metrics = {
        f"retrieval_recall_at_{k}": sum(recalls) / len(recalls),
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
        f"ndcg_at_{k}": sum(ndcgs) / len(ndcgs),
    }
    if citation_correctness is not None:
        if len(citation_correctness) == 0 or any(
            not isinstance(value, bool) for value in citation_correctness
        ):
            raise ValueError("citation_correctness must contain non-empty boolean judgments")
        metrics["citation_accuracy"] = sum(citation_correctness) / len(citation_correctness)
    if groundedness_scores is not None:
        if len(groundedness_scores) == 0 or any(
            not math.isfinite(score) or not 0 <= score <= 1 for score in groundedness_scores
        ):
            raise ValueError("groundedness scores must be non-empty values in [0, 1]")
        metrics["groundedness"] = sum(groundedness_scores) / len(groundedness_scores)
    if generation_latencies_seconds is not None:
        if len(generation_latencies_seconds) == 0 or any(
            not math.isfinite(value) or value < 0 for value in generation_latencies_seconds
        ):
            raise ValueError("generation latencies must be non-empty, finite, and non-negative")
        metrics["generation_latency_seconds"] = (
            sum(generation_latencies_seconds) / len(generation_latencies_seconds)
        )
    return {name: float(value) for name, value in metrics.items()}
