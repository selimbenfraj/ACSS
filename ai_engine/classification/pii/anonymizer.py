"""Stateless scikit-learn transformer for deterministic PII redaction."""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
from collections.abc import Iterable, Mapping

import phonenumbers
from phonenumbers import Leniency, PhoneNumberMatcher
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ai_engine.classification.pii.patterns import (
    EMAIL_PATTERN,
    IP_CANDIDATE_PATTERN,
    URL_PATTERN,
    URL_TRAILING_PUNCTUATION,
)


_PLACEHOLDERS = {
    "email": "[EMAIL]",
    "phone": "[PHONE]",
    "url": "[URL]",
    "ip": "[IP]",
}
_PRIORITY = {"url": 0, "email": 1, "ip": 2, "phone": 3}
ANONYMIZER_VERSION = "1.0.0"


@dataclass(frozen=True, order=True)
class PIIMatch:
    """PII span metadata; intentionally excludes the matched source value."""

    start: int
    end: int
    category: str


class PIIAnonymizer(TransformerMixin, BaseEstimator):
    """Redact supported PII with deterministic rules and no learned state.

    ``default_phone_region`` is the ISO 3166-1 alpha-2 region used only for
    national-format phone numbers without an international calling code. ACSS
    defaults to Tunisia (``TN``). Explicit ``+`` numbers are parsed globally.

    Null and non-string values are rejected. The transformer never logs text.
    It does not detect names, organizations, or undocumented customer/ticket
    identifier formats; those require separate agreement and evaluation.
    """

    def __init__(self, default_phone_region: str = "TN") -> None:
        self.default_phone_region = default_phone_region
        # Persisted in newly serialized pipelines; old artifacts without this
        # field are reported as unversioned by the property below.
        self._anonymizer_version = ANONYMIZER_VERSION

    @property
    def version(self) -> str:
        """Return the persisted ruleset version, or identify legacy artifacts."""
        return getattr(self, "_anonymizer_version", "unversioned")

    def fit(self, X: Iterable[str], y: object = None) -> PIIAnonymizer:
        """Validate input and return self without learning from any partition."""
        self._validate_texts(X)
        if (
            not isinstance(self.default_phone_region, str)
            or len(self.default_phone_region) != 2
            or not self.default_phone_region.isalpha()
        ):
            raise ValueError("default_phone_region must be a two-letter ISO region")
        known_regions = {
            region
            for regions in phonenumbers.COUNTRY_CODE_TO_REGION_CODE.values()
            for region in regions
        }
        if self.default_phone_region.upper() not in known_regions:
            raise ValueError("default_phone_region is not supported by phonenumbers")
        return self

    def transform(self, X: Iterable[str]) -> list[str]:
        """Return anonymized text in input order without retaining source values."""
        check_is_fitted(self, attributes=["default_phone_region"])
        texts = self._validate_texts(X)
        return [self.anonymize_text(text) for text in texts]

    def detect(self, text: str) -> tuple[PIIMatch, ...]:
        """Return ordered span offsets and categories, never matched values."""
        self._validate_texts([text])
        candidates: list[PIIMatch] = []

        # Redact complete URLs first so embedded email/IP-like query parameters
        # cannot be inconsistently retained as separate tokens.
        for match in URL_PATTERN.finditer(text):
            end = match.end()
            while end > match.start() and text[end - 1] in URL_TRAILING_PUNCTUATION:
                end -= 1
            if end > match.start():
                candidates.append(PIIMatch(match.start(), end, "url"))

        for match in EMAIL_PATTERN.finditer(text):
            candidates.append(PIIMatch(match.start(), match.end(), "email"))

        for match in IP_CANDIDATE_PATTERN.finditer(text):
            candidate = match.group(0).rstrip(".")
            candidate_end = match.start() + len(candidate)
            if ":" not in candidate and candidate.count(".") != 3:
                continue
            try:
                ipaddress.ip_address(candidate)
            except ValueError:
                continue
            candidates.append(PIIMatch(match.start(), candidate_end, "ip"))

        try:
            phone_matches = PhoneNumberMatcher(
                text,
                self.default_phone_region.upper(),
                leniency=Leniency.VALID,
            )
            for match in phone_matches:
                if phonenumbers.is_valid_number(match.number):
                    candidates.append(PIIMatch(match.start, match.end, "phone"))
        except phonenumbers.NumberParseException:
            # A malformed candidate is not a validated phone number.
            pass

        accepted: list[PIIMatch] = []
        for candidate in sorted(
            candidates,
            key=lambda item: (item.start, _PRIORITY[item.category], -(item.end - item.start)),
        ):
            if any(
                candidate.start < existing.end and existing.start < candidate.end
                for existing in accepted
            ):
                continue
            accepted.append(candidate)
        return tuple(sorted(accepted, key=lambda item: item.start))

    def anonymize_text(self, text: str) -> str:
        """Redact all recognized spans while preserving surrounding context."""
        matches = self.detect(text)
        parts: list[str] = []
        cursor = 0
        for match in matches:
            parts.append(text[cursor : match.start])
            parts.append(_PLACEHOLDERS[match.category])
            cursor = match.end
        parts.append(text[cursor:])
        return "".join(parts)

    @staticmethod
    def _validate_texts(X: Iterable[str]) -> list[str]:
        if isinstance(X, (str, bytes, Mapping)):
            raise TypeError("PIIAnonymizer expects a sequence of text strings")
        try:
            texts = list(X)
        except TypeError:
            raise TypeError("PIIAnonymizer expects a sequence of text strings") from None
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("PIIAnonymizer accepts strings only; nulls are not allowed")
        return texts
