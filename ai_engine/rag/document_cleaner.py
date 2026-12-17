"""Conservative Unicode normalization for untrusted knowledge text."""

from __future__ import annotations

import unicodedata


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("document text must be a string")
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return "\n".join(line for line in lines if line)
