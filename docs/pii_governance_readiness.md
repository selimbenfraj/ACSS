# ACSS PII Governance and Technical Readiness

## Scope and current decision

This audit inspects the PII implementation and synthetic tests only. No ticket
CSV or real ticket was opened, no training was run, and no MLflow service was
configured. The repository does not contain an explicit data-owner approval,
approved access conditions, retention/deletion rules, or approved acceptance
thresholds for real-ticket evaluation. Real-data evaluation is therefore
**blocked** pending the governance decisions listed below.

## Technical audit

### Implemented

- `PIIAnonymizer` runs as the first step of the scikit-learn pipeline, before
  `TfidfVectorizer` and `LinearSVC` (`ai_engine/classification/preprocessing.py`).
- `train_classifier` fits the supplied training texts through that complete
  pipeline. Prediction on raw text uses the same pipeline. Save/load validates
  and preserves the PII, TF-IDF, and classifier steps
  (`ai_engine/classification/train.py`, `ai_engine/classification/predict.py`).
- Detection returns only `PIIMatch(start, end, category)` metadata; the match
  type contains no field for the source value. The transformer has no logging
  calls. Input validation errors use generic messages rather than echoing the
  input (`ai_engine/classification/pii/anonymizer.py`).
- Current supported detectors are email and URL patterns, IPv4/IPv6 candidates
  validated with `ipaddress`, and phone candidates checked with
  `phonenumbers`. National phone parsing defaults to `TN`; international
  candidates are parsed by the library. URL overlap precedence is applied
  before accepting other spans.
- The anonymizer exposes a persisted `version` value. New instances record
  `1.0.0` in serialized state; artifacts predating this field report
  `unversioned`. Existing model pipelines retain their format and load path.

### Tested synthetically

`tests/unit/test_pii_anonymizer.py` checks redaction before TF-IDF, synthetic
secret exclusion from vocabulary, consistent transformation on inference,
serialization/reload, anonymizer version persistence, legacy unversioned
state, idempotence, overlap handling, and synthetic absence of source values
from detection results, exceptions, and captured logs. Classification tests
also check full-pipeline persistence and generic prediction input errors.

These tests demonstrate behavior for their synthetic fixtures only. They do
not establish complete anonymization, resistance to every log/exception path,
or PII coverage on ACSS data.

### Not implemented or not validated

- Names, organizations, and customer/ticket identifiers are not detected.
- No detector has been evaluated against an approved, annotated real-ticket
  sample. Synthetic scores are not estimates of real-world precision/recall.
- Phone parsing validates candidate format/numbering-plan metadata; it does
  not establish whether a number is assigned, personal, or actually present
  in ACSS text.
- The repository does not demonstrate production logging configuration,
  access-control enforcement, encrypted temporary storage, or deletion
  behavior for an evaluation environment.
- Joblib artifacts must only be loaded from trusted, access-controlled sources;
  artifact loading is not a security boundary for untrusted files.

## Anonymizer version traceability

`PIIAnonymizer.version` identifies the implemented ruleset and is serialized
inside newly saved model pipelines. The current ruleset is `1.0.0`. Increment
the version whenever detection rules, overlap precedence, replacement
behavior, or default phone-region behavior changes. Keep the corresponding
synthetic regression tests with each change and document the change and test
coverage here or in the PII documentation. Record the persisted version with
the model's release metadata when that metadata path is implemented. Do not
rewrite older artifacts; report their missing version as `unversioned` and
require a deliberate compatibility decision before using them for a
controlled evaluation.

The serialized transformer also retains its configuration, including
`default_phone_region`. A version alone does not replace recording or
reviewing that configuration.

## Governance checklist before any real-data evaluation

All items below are **not evidenced as approved in this repository** and must
be completed by the responsible owners before data access:

- [ ] Data owner / responsible person is identified and has given explicit,
  recorded approval for this evaluation.
- [ ] Authorized purpose, dataset/sample scope, and permitted processing are
  documented.
- [ ] Named roles/persons permitted to access raw and annotated text are
  documented.
- [ ] Evaluation environment, access controls, auditability, and any
  temporary-storage protections are approved.
- [ ] Retention duration for source sample, annotations, and intermediate
  files is specified.
- [ ] Deletion procedure, responsible operator, and completion evidence are
  specified.
- [ ] Rules for publishing aggregate metrics, including minimum cohort sizes
  and suppression of small counts, are approved.
- [ ] Acceptance thresholds are approved for each evaluated PII category and
  language; the repository defines no validated thresholds.
- [ ] Minimum sample/entity volumes per category and language are approved.
- [ ] The aggregate decision rule for pass, fail, or inconclusive results is
  approved, including how annotator disagreements are handled.
- [ ] Language coverage and annotation guidance are approved, including
  French, Arabic, mixed-language text, and any other in-scope languages.
- [ ] The permitted handling of evaluation failures and accidental exposure
  is documented.

## Controlled evaluation protocol (after approval)

1. Verify the recorded approval and all checklist decisions before obtaining
   or opening the sample. If any item is missing, stop without loading data.
2. Use an access-controlled environment and an approved sample. Do not send
   text to logs, MLflow, external services, model artifacts, or this document.
3. Have two authorized annotators label category and character-span offsets;
   adjudicate disagreements without retaining examples in reports.
4. Evaluate email, phone, URL, IPv4, and IPv6 separately, stratified by the
   approved language groups. Treat business identifiers/numbers as explicit
   negative controls. Keep names, organizations, and business IDs out of
   coverage claims until separately supported and approved.
5. For phone numbers, report (a) candidate parsing/validity behavior and
   (b) span-level text detection quality separately. Include false positives
   on business numbers; do not interpret numbering-plan validity as proof of
   personal identity or real-world assignment.
6. Match spans using the approved matching rule. The proposed rule is exact
   category plus exact `(start, end)` offsets, one-to-one; duplicates count
   as FP and unmatched annotations as FN. Compute TP, FP, FN, precision,
   recall, and F1 per category and language where approved volumes permit.
7. Retain and publish only the aggregate counts/metrics authorized by the
   data owner. Do not report text, identifiers, examples, or text-bearing
   false-negative details. Apply approved small-cell suppression.
8. Compare results with the pre-approved thresholds and decision rule. Report
   a category as inconclusive if approved minimum volumes are not met.
9. Apply the approved deletion procedure and retain only permitted evidence
   of deletion and approved aggregates.

No thresholds or minimum volumes are proposed here as ACSS-approved values.
They remain decisions for the data owner and project stakeholders.

## Readiness conclusion

The implementation is technically traceable and has synthetic regression
coverage for its supported paths. It is **not ready for real-data evaluation**
until explicit approval, processing/access conditions, retention and
deletion rules, publication rules, language scope, minimum volumes, and
acceptance thresholds are documented and verified. This audit does not
authorize real-data evaluation or training.
