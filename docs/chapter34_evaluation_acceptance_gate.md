# Chapter 34 — Final Evaluation Acceptance Gate

## Purpose and boundary

`mlops.evaluation.acceptance.evaluate_final_test_acceptance` checks the
completeness of one frozen final classification evaluation against metric
floors explicitly supplied by its caller. It does not provide project-approved
threshold values, read datasets, train a model, log to MLflow, register a
model, create an approval record, or promote an alias.

A passing technical decision is not a business or production approval. Registry
promotion remains a separate explicit operation with its own provenance and
approval-reference checks.

## Evidence contract

The caller supplies:

- The five calculated classification metrics: accuracy, macro precision,
  macro recall, macro F1, and weighted F1.
- A non-empty mapping of explicitly approved metric minimums. This module
  defines no threshold defaults.
- Dataset provenance and version.
- `evaluation_split="test"` and `protocol_frozen=True`.
- `evaluation_count=1`, `test_used_for_selection=False`, and
  `test_used_for_calibration=False`.

All five metrics must be finite values in `[0, 1]`. Configured minima must name
supported metrics and also be finite values in `[0, 1]`. Missing or invalid
evidence returns a rejected decision with aggregate reasons; invalid policy
configuration raises `ValueError`. No ticket text or examples are accepted or
retained.

## Reuse and tests

`mlops.mlflow.registry.validate_metrics` remains available for compatibility
and imports the shared threshold checker from
`mlops.evaluation.acceptance.validate_metrics`. Registration and promotion
therefore keep using the same finite-metric comparison logic.

`tests/unit/test_acceptance_gate.py` uses only in-memory synthetic metric
mappings. It covers successful evidence, wrong split, unfrozen protocol,
repeated test evaluation, test leakage, missing metrics, threshold failure,
non-finite/out-of-range values, and invalid policy configuration. No model is
trained by these tests.

## Current status

The gate is a reusable technical check only. The repository has no approved
business threshold set, no authenticated approval service, and no automatic
path from this result to production serving. A synthetic fixture may pass the
technical test; that result must never be interpreted as validation of ACSS
data or a deployable model.
