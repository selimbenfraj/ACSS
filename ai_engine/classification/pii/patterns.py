"""Deterministic candidate patterns used by the PII anonymizer.

Patterns identify candidates only. Phone and IP candidates are validated by
their dedicated parsers before they are accepted for redaction.
"""

from __future__ import annotations

import re


EMAIL_PATTERN = re.compile(
    r"(?<![\w.+-])[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?"
    r"(?:\.[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?)+",
    re.IGNORECASE,
)

URL_PATTERN = re.compile(
    r"(?i)(?<![\w@])(?:https?://|www\.)[^\s<>\"']+"
)
URL_TRAILING_PUNCTUATION = ".,;:!?)]}"

IP_CANDIDATE_PATTERN = re.compile(
    r"(?<![0-9A-Fa-f:.])[0-9A-Fa-f:.]{2,}(?![0-9A-Fa-f:.])"
)
