# Classification PII Anonymization

The classification pipeline applies a stateless `PIIAnonymizer` before TF-IDF.
It uses deterministic email and URL candidate patterns, `ipaddress` validation
for IPv4/IPv6 candidates, and `phonenumbers` validation for phone candidates.
National-format numbers use the configured default region `TN`; international
numbers with a `+` calling code are parsed globally. Only numbers accepted as
valid by the library are replaced. This reduces false positives from arbitrary
business numbers but cannot guarantee that every real phone number is found.

Recognized values are replaced with category markers (`[EMAIL]`, `[PHONE]`,
`[URL]`, `[IP]`). URLs are handled before email/IP extraction so embedded
values are redacted as part of the complete URL. The transformer's `fit` stores
no learned state, and the same transformation runs during fit and prediction.
The scikit-learn pipeline serializes the anonymizer with TF-IDF and Linear SVM.

Ticket/client identifiers are not recognized because ACSS has not agreed on
their embedded-text formats. Names and organizations are not detected; this
phase intentionally adds no NER package or model. Deterministic patterns and
phone/IP validation are incomplete PII controls, not proof that text is safe.

## Synthetic benchmark (Phase 2.7)

`tests/unit/test_pii_anonymizer.py` contains a structured fixture of synthetic
texts with annotated character spans. It covers email addresses, Tunisian and
international phone-shaped strings, HTTP/HTTPS and `www` URLs, IPv4, IPv6,
adjacent punctuation, multiple entities in one text, and URL-contained
email/IP-like strings. Business order references, dates, version strings and
ordinary numbers are negative controls. All domains use reserved `.test`
examples or documentation IP ranges. Phone positives use deliberately invalid
fictional strings handled by a test-only matcher; they do not validate the
phone library's recognition of real-world numbering plans.

Matching is exact by category and `(start, end)` offsets. Each detected span
can match at most one expected span. An unmatched detection is one FP,
including duplicates; each unmatched supported annotation is one FN. Metrics
are calculated on supported categories only. In an overlapping URL case,
the URL is the single expected span, so embedded query values are not counted
again. Person and organization annotations are marked unsupported and omitted
from all TP/FP/FN and metric calculations.

| Category | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Email | 2 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| Phone-shaped fixtures | 3 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| URL | 4 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| IP | 2 | 0 | 0 | 1.00 | 1.00 | 1.00 |

These are aggregate results from a small, curated synthetic regression set.
They measure expected code-path behavior on those fixtures only; they are not
estimates of precision, recall, or PII coverage on ACSS tickets. Names and
organizations are not implemented and have no measured recall. Client/ticket
identifiers are also unsupported because their formats have not been agreed.
No NER package or model is included.

Additional synthetic checks cover idempotence, redaction precedence,
preservation of business vocabulary, anonymization before TF-IDF, absence of
synthetic contact tokens from the fitted vocabulary, train/prediction
transformation consistency, and joblib round-trip of the complete pipeline.
They do not constitute a test for every possible sensitive string or leak.

Real-data evaluation requires a separately approved, access-controlled,
multilingual annotated benchmark and aggregate-only reporting. It must be
reviewed independently; these synthetic results do not authorize real-data
training or establish that any real ticket is safe to process.
