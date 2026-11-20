"""Synthetic-only privacy tests; aggregate metrics are not ACSS coverage claims."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re
from types import SimpleNamespace

import joblib
import pytest

import ai_engine.classification.pii.anonymizer as anonymizer_module
from ai_engine.classification.pii import PIIAnonymizer
from ai_engine.classification.preprocessing import (
    TfidfSvmConfig,
    build_tfidf_svm_pipeline,
)


@dataclass(frozen=True)
class AnnotatedSpan:
    start: int
    end: int
    category: str
    supported: bool = True


@dataclass(frozen=True)
class SyntheticCase:
    text: str
    annotations: tuple[AnnotatedSpan, ...]


def _use_fictional_phone_matcher(monkeypatch):
    """Recognize deliberately invalid phone-shaped fixtures without real numbers."""
    patterns = (
        re.compile(r"\+216 \(00\) 000-007"),
        re.compile(r"(?<!\w)00-000-007(?!\w)"),
        re.compile(r"\+999 \(00\) 000-007"),
        re.compile(r"\+999 00 000 007"),
    )

    class FictionalMatcher:
        def __init__(self, text, region, *, leniency):
            self.matches = [
                SimpleNamespace(start=m.start(), end=m.end(), number=SimpleNamespace(is_fictional=True))
                for pattern in patterns
                for m in pattern.finditer(text)
            ]

        def __iter__(self):
            return iter(sorted(self.matches, key=lambda match: match.start))

    monkeypatch.setattr(anonymizer_module, "PhoneNumberMatcher", FictionalMatcher)
    monkeypatch.setattr(
        anonymizer_module.phonenumbers,
        "is_valid_number",
        lambda number: getattr(number, "is_fictional", False),
    )


def _annotate(text, category, value, *, start_at=0, supported=True):
    start = text.index(value, start_at)
    return AnnotatedSpan(start, start + len(value), category, supported)


def _synthetic_benchmark():
    email_text = (
        "Mail demo.user@example.test, then "
        "qa+alerts@sub.example.test."
    )
    phone_text = (
        "TN +216 (00) 000-007; local 00-000-007; "
        "international +999 (00) 000-007."
    )
    url_text = (
        "HTTP https://example.test/a; HTTP http://example.test/b, "
        "and www.example.test/c."
    )
    ip_text = "IPv4 (192.0.2.9), IPv6 [2001:db8::2]."
    overlap_text = (
        "Portal https://account.example.test/contact?"
        "email=demo%40example.test&host=192.0.2.10."
    )
    names_text = "Assigned to Fictional Person at Example Organization."
    return (
        SyntheticCase(
            email_text,
            (
                _annotate(email_text, "email", "demo.user@example.test"),
                _annotate(email_text, "email", "qa+alerts@sub.example.test"),
            ),
        ),
        SyntheticCase(
            phone_text,
            (
                _annotate(phone_text, "phone", "+216 (00) 000-007"),
                _annotate(phone_text, "phone", "00-000-007"),
                _annotate(phone_text, "phone", "+999 (00) 000-007"),
            ),
        ),
        SyntheticCase(
            url_text,
            (
                _annotate(url_text, "url", "https://example.test/a"),
                _annotate(url_text, "url", "http://example.test/b"),
                _annotate(url_text, "url", "www.example.test/c"),
            ),
        ),
        SyntheticCase(
            ip_text,
            (
                _annotate(ip_text, "ip", "192.0.2.9"),
                _annotate(ip_text, "ip", "2001:db8::2"),
            ),
        ),
        # Outer URL is the expected entity. Embedded email/IP-like parameters
        # are protected by redacting the full URL and are not double-counted.
        SyntheticCase(
            overlap_text,
            (
                _annotate(
                    overlap_text,
                    "url",
                    "https://account.example.test/contact?"
                    "email=demo%40example.test&host=192.0.2.10",
                ),
            ),
        ),
        # Negative controls: ordinary business numbers, dates, versions, and
        # order references are not annotated as PII.
        SyntheticCase(
            "Order ACSS-2026-001234; release 10.2.4; batch 12345678.",
            (),
        ),
        # Explicitly unsupported labels are retained as a coverage reminder,
        # but excluded from detector recall/precision calculations.
        SyntheticCase(
            names_text,
            (
                _annotate(names_text, "person", "Fictional Person", supported=False),
                _annotate(
                    names_text,
                    "organization",
                    "Example Organization",
                    supported=False,
                ),
            ),
        ),
    )


def test_redacts_simple_and_complex_synthetic_emails():
    anonymizer = PIIAnonymizer().fit(["unused synthetic input"])

    result = anonymizer.transform(
        ["Contact demo.user@example.test or qa+alerts@sub.example.test."]
    )[0]

    assert result == "Contact [EMAIL] or [EMAIL]."


def test_redacts_fictional_tunisian_and_international_phone_shapes(monkeypatch):
    _use_fictional_phone_matcher(monkeypatch)
    anonymizer = PIIAnonymizer(default_phone_region="TN").fit(["fit only"])

    result = anonymizer.transform(
        ["TN +216 (00) 000-007; local 00-000-007; intl +999 (00) 000-007."]
    )[0]

    assert result == "TN [PHONE]; local [PHONE]; intl [PHONE]."


def test_keeps_ambiguous_business_numbers_and_invalid_phone_candidates():
    anonymizer = PIIAnonymizer().fit(["fit only"])
    business = "Order ACSS-2026-001234; release 10.2.4; invalid +216 00 000 000."

    assert anonymizer.transform([business]) == [business]


def test_redacts_http_and_https_urls_and_handles_embedded_email_consistently():
    anonymizer = PIIAnonymizer().fit(["fit only"])

    result = anonymizer.transform(
        [
            "See http://example.test/path?q=contact%40example.test, "
            "and https://example.test/mail?to=demo@example.test."
        ]
    )[0]

    assert result == "See [URL], and [URL]."


def test_redacts_valid_synthetic_ipv4_ipv6_and_preserves_sentence_punctuation():
    anonymizer = PIIAnonymizer().fit(["fit only"])

    result = anonymizer.transform(
        ["Hosts 192.0.2.10 and 2001:db8::1. are examples."]
    )[0]

    assert result == "Hosts [IP] and [IP]. are examples."


def test_non_pii_empty_and_null_contract():
    anonymizer = PIIAnonymizer().fit(["fit only"])

    assert anonymizer.transform(["Routine status update.", ""]) == [
        "Routine status update.",
        "",
    ]
    with pytest.raises(TypeError, match="strings only"):
        anonymizer.transform([None])


def test_overlaps_are_redacted_once_with_url_precedence():
    anonymizer = PIIAnonymizer().fit(["fit only"])
    text = "https://example.test/contact?email=demo@example.test"

    matches = anonymizer.detect(text)

    assert [(match.category, text[match.start : match.end]) for match in matches] == [
        ("url", text)
    ]
    assert anonymizer.anonymize_text(text) == "[URL]"


def test_anonymization_is_idempotent_and_fit_learns_no_state():
    anonymizer = PIIAnonymizer()
    state_before = vars(anonymizer).copy()
    anonymizer.fit(["synthetic training data"])
    once = anonymizer.transform(["demo.user@example.test"])[0]
    twice = anonymizer.transform([once])[0]

    assert vars(anonymizer) == state_before
    assert once == twice == "[EMAIL]"


def test_joblib_round_trip_preserves_stateless_transformer(tmp_path):
    anonymizer = PIIAnonymizer(default_phone_region="TN").fit(["synthetic"])
    artifact = tmp_path / "pii.joblib"
    joblib.dump(anonymizer, artifact)

    restored = joblib.load(artifact)

    assert restored.transform(["demo@example.test"]) == ["[EMAIL]"]
    assert restored.default_phone_region == "TN"
    assert restored.version == "1.0.0"


def test_legacy_anonymizer_state_is_identified_as_unversioned():
    anonymizer = PIIAnonymizer()
    del anonymizer._anonymizer_version

    assert anonymizer.version == "unversioned"


def test_detection_results_errors_and_logs_do_not_expose_sensitive_text(caplog):
    sensitive = "synthetic-secret-user@example.test"
    anonymizer = PIIAnonymizer().fit(["synthetic fit data"])

    matches = anonymizer.detect(sensitive)
    assert [(match.start, match.end, match.category) for match in matches] == [
        (0, len(sensitive), "email")
    ]
    assert sensitive not in repr(matches)
    with pytest.raises(TypeError) as error:
        anonymizer.transform([sensitive, None])
    assert sensitive not in str(error.value)
    assert sensitive not in caplog.text


def test_pipeline_anonymizes_before_tfidf_and_prediction_uses_same_transform(
    monkeypatch, tmp_path
):
    _use_fictional_phone_matcher(monkeypatch)
    texts = [
        "incident marker uniqueuser987@privateexample.test tokenchange",
        "request marker call +216 (00) 000-007 tokenstatus",
        "problem marker https://hiddenhost.example.test/secretpath987 tokenrepair",
        "change marker host 192.0.2.10 tokenpolicy",
    ]
    labels = ["Incident", "Request", "Problem", "Change"]
    model = build_tfidf_svm_pipeline(TfidfSvmConfig(min_df=1))
    model.fit(texts, labels)

    vocabulary = model.named_steps["tfidf"].vocabulary_
    assert not {
        "uniqueuser987",
        "privateexample",
        "216",
        "hiddenhost",
        "secretpath987",
        "192",
        "0",
        "2",
        "10",
    } & set(vocabulary)
    assert model.predict(["incident marker uniqueuser987@privateexample.test tokenchange"])[0] == "Incident"
    assert model.named_steps["pii"].transform(texts) == [
        "incident marker [EMAIL] tokenchange",
        "request marker call [PHONE] tokenstatus",
        "problem marker [URL] tokenrepair",
        "change marker host [IP] tokenpolicy",
    ]
    artifact = tmp_path / "pipeline.joblib"
    joblib.dump(model, artifact)
    restored = joblib.load(artifact)
    assert restored.predict([texts[0]]) == model.predict([texts[0]])
    assert restored.named_steps["pii"].version == "1.0.0"


def test_fit_transform_and_transform_apply_identical_rules():
    texts = ["demo@example.test", "https://example.test/path"]
    fit_transformer = PIIAnonymizer().fit(texts)
    transform_only = PIIAnonymizer().fit(["unrelated synthetic data"])

    assert fit_transformer.fit_transform(texts) == transform_only.transform(texts)


def test_rejects_unknown_phone_region():
    with pytest.raises(ValueError, match="not supported"):
        PIIAnonymizer(default_phone_region="ZZ").fit(["synthetic"])


def test_synthetic_span_benchmark_reports_aggregate_metrics_only(monkeypatch):
    _use_fictional_phone_matcher(monkeypatch)
    anonymizer = PIIAnonymizer().fit(["synthetic fit data"])
    totals = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for case in _synthetic_benchmark():
        expected_by_category = defaultdict(list)
        for span in case.annotations:
            if span.supported:
                expected_by_category[span.category].append((span.start, span.end))
        detected_by_category = defaultdict(list)
        for match in anonymizer.detect(case.text):
            detected_by_category[match.category].append((match.start, match.end))

        # Exact category + exact span matching. Each detected span may match at
        # most one annotation; duplicate predictions count as false positives.
        categories = set(expected_by_category) | set(detected_by_category)
        for category in categories:
            unmatched_expected = list(expected_by_category[category])
            for detected_span in detected_by_category[category]:
                try:
                    index = unmatched_expected.index(detected_span)
                except ValueError:
                    totals[category]["fp"] += 1
                else:
                    totals[category]["tp"] += 1
                    unmatched_expected.pop(index)
            totals[category]["fn"] += len(unmatched_expected)

    metrics = {}
    for category, counts in totals.items():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        metrics[category] = {**counts, "precision": precision, "recall": recall, "f1": f1}

    assert metrics == {
        "email": {"tp": 2, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0},
        "phone": {"tp": 3, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0},
        "url": {"tp": 4, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0},
        "ip": {"tp": 2, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0},
    }


def test_extension_formats_and_ner_are_not_silently_enabled():
    anonymizer = PIIAnonymizer().fit(["synthetic"])
    text = "Ticket ACSS-INC-12345 for Fictional Org"

    assert anonymizer.transform([text]) == [text]
