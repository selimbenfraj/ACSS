"""Lane-safe lexical retrieval and deterministic Reciprocal Rank Fusion."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re


TOKEN_PATTERN = re.compile(r"\w+|\d+(?:\.\d+)*", re.UNICODE)


@dataclass(frozen=True)
class RetrievalHit:
    chunk_id: str
    document_id: str
    document_version: int
    title: str
    text: str
    lane: str | None
    visibility_scope: str
    language: str | None
    page: int | None
    section: str | None
    score: float
    rank: int
    retrieval_method: str


def _tokens(text: str) -> list[str]:
    return [token.casefold() for token in TOKEN_PATTERN.findall(text)]


def allowed_for_lane(item, lane: str) -> bool:
    return item.publication_status == "APPROVED" and item.active and (
        item.visibility_scope == "SHARED_APPROVED" or item.lane == lane
    )


class BM25Retriever:
    name = "bm25"
    version = "acss-bm25-v1"

    def retrieve(self, query: str, chunks: list, *, lane: str, top_k: int = 10) -> list[RetrievalHit]:
        if not query.strip() or top_k < 1:
            return []
        scoped = [chunk for chunk in chunks if allowed_for_lane(chunk.document, lane)]
        if not scoped:
            return []
        query_terms = _tokens(query)
        tokenized = [_tokens(chunk.text) for chunk in scoped]
        count = len(tokenized)
        average_length = sum(len(tokens) for tokens in tokenized) / max(count, 1)
        document_frequency: Counter[str] = Counter()
        for tokens in tokenized:
            document_frequency.update(set(tokens))
        scores: list[tuple[float, object]] = []
        k1, b = 1.5, 0.75
        for chunk, tokens in zip(scoped, tokenized, strict=True):
            frequencies = Counter(tokens)
            score = 0.0
            for term in query_terms:
                frequency = frequencies[term]
                if not frequency:
                    continue
                df = document_frequency[term]
                inverse = math.log(1 + (count - df + 0.5) / (df + 0.5))
                denominator = frequency + k1 * (1 - b + b * len(tokens) / max(average_length, 1.0))
                score += inverse * frequency * (k1 + 1) / denominator
            if score > 0:
                scores.append((score, chunk))
        scores.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        return [
            RetrievalHit(
                chunk_id=row.chunk_id, document_id=row.document.document_id,
                document_version=row.document.version, title=row.document.title,
                text=row.text, lane=row.document.lane,
                visibility_scope=row.document.visibility_scope,
                language=row.document.language, page=row.page, section=row.section,
                score=float(score), rank=rank, retrieval_method=self.version,
            )
            for rank, (score, row) in enumerate(scores[:top_k], start=1)
        ]


def reciprocal_rank_fusion(
    result_lists: list[list[RetrievalHit]], *, rrf_k: int = 60, top_k: int = 10
) -> list[RetrievalHit]:
    if rrf_k < 1 or top_k < 1:
        raise ValueError("rrf_k and top_k must be positive")
    fused: dict[str, tuple[float, RetrievalHit]] = {}
    for result_list in result_lists:
        seen: set[str] = set()
        for hit in result_list:
            if hit.chunk_id in seen:
                continue
            seen.add(hit.chunk_id)
            old_score, _ = fused.get(hit.chunk_id, (0.0, hit))
            fused[hit.chunk_id] = (old_score + 1.0 / (rrf_k + hit.rank), hit)
    ordered = sorted(fused.values(), key=lambda item: (-item[0], item[1].chunk_id))[:top_k]
    return [
        RetrievalHit(**{**hit.__dict__, "score": score, "rank": rank, "retrieval_method": "rrf-v1"})
        for rank, (score, hit) in enumerate(ordered, start=1)
    ]
