"""Stable structure-aware chunking with deterministic word-token budgets."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import re
from collections.abc import Sequence
import os

from ai_engine.rag.document_loader import ExtractedSection
from ai_engine.rag.document_cleaner import normalize_text


CHUNKING_CONFIG_VERSION = "acss-structure-word-chunks-v1"
WORD_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def chunking_settings() -> tuple[int, int]:
    """Read bounded target/overlap word-token settings without hidden defaults."""
    try:
        target = int(os.getenv("ACSS_RAG_CHUNK_SIZE", "400"))
        overlap = int(os.getenv("ACSS_RAG_CHUNK_OVERLAP", "60"))
    except ValueError:
        raise ValueError("RAG chunk size settings must be integers") from None
    if not 1 <= target <= 480 or not 0 <= overlap < target or target + overlap > 480:
        raise ValueError("RAG chunk size settings are outside supported bounds")
    return target, overlap


def chunking_config_version(target_tokens: int, overlap_tokens: int) -> str:
    if not 1 <= target_tokens <= 480 or not 0 <= overlap_tokens < target_tokens or target_tokens + overlap_tokens > 480:
        raise ValueError("invalid document chunk configuration")
    return f"{CHUNKING_CONFIG_VERSION}-t{target_tokens}-o{overlap_tokens}"


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    text: str
    ordinal: int
    page: int | None
    section: str | None


def chunk_sections(
    sections: Sequence[ExtractedSection],
    *, document_id: str, version: int, target_tokens: int = 400,
    overlap_tokens: int = 60, max_tokens: int = 480,
) -> tuple[DocumentChunk, ...]:
    if not document_id or version < 1 or not 1 <= target_tokens <= max_tokens <= 2000:
        raise ValueError("invalid document identity or chunk size configuration")
    if not 0 <= overlap_tokens < target_tokens or target_tokens + overlap_tokens > max_tokens:
        raise ValueError("overlap_tokens must be smaller than target_tokens")
    output: list[DocumentChunk] = []
    buffered: list[tuple[str, int | None, str | None]] = []

    def flush() -> None:
        nonlocal buffered
        if not buffered:
            return
        token_rows = [row for row in buffered if row[0]]
        text = " ".join(row[0] for row in token_rows).strip()
        if text:
            ordinal = len(output)
            page = next((row[1] for row in token_rows if row[1] is not None), None)
            section = next((row[2] for row in reversed(token_rows) if row[2]), None)
            digest = sha256(f"{document_id}\0{version}\0{ordinal}\0{text}".encode("utf-8")).hexdigest()
            output.append(DocumentChunk(f"chunk-{digest}", text, ordinal, page, section))
        buffered = []

    for section in sections:
        cleaned = normalize_text(section.text)
        if not cleaned:
            continue
        paragraphs = [part.strip() for part in re.split(r"\n{2,}", cleaned) if part.strip()]
        for paragraph in paragraphs or [cleaned]:
            tokens = WORD_PATTERN.findall(paragraph)
            if not tokens:
                continue
            if len(tokens) > max_tokens:
                pieces = [tokens[index:index + target_tokens] for index in range(0, len(tokens), target_tokens - overlap_tokens)]
            else:
                pieces = [tokens]
            for piece in pieces:
                if buffered and len(buffered) + len(piece) > target_tokens:
                    previous = buffered[-overlap_tokens:] if overlap_tokens else []
                    flush()
                    buffered.extend(previous)
                buffered.extend((token, section.page, section.section) for token in piece)
                if len(buffered) >= max_tokens:
                    flush()
    flush()
    return tuple(output)
