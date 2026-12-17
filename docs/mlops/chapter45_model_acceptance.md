# Chapter 45 — Model Acceptance & Quality Gate

## Scope and status

This chapter implements a reproducible, fail-closed acceptance gate. It decides
whether the **evidence** for a candidate is sufficient and coherent; it does not
train, download, re-evaluate a test split, register, promote, deploy, or serve a
model. No business threshold is supplied by this repository.

Outcome: **no ACSS candidate is accepted by this chapter.** Two candidates are
`BLOCKED` and one is `REJECTED`. No Registry alias changed and no champion was
created.

Existing Chapter 45 work (`docs/chapter45_model_acceptance.md`,
`mlops/evaluation/model_acceptance.py`, `tests/unit/test_model_acceptance.py`)
was preserved unchanged. This chapter adds a separate, broader gate module and
reuses that existing business layer rather than replacing it.

## Acceptance framework

Implementation: `mlops/evaluation/model_acceptance_gate.py`. Runner:
`scripts/run_model_acceptance_gate.py`. Generated evidence report:
`docs/mlops/chapter45_acceptance_report.json`.

The gate returns one of four explicit statuses:

| Status | Meaning |
|---|---|
| `ACCEPTED` | Every mandatory check passed **and** an authorized caller supplied all business approvals. |
| `REJECTED` | At least one check was violated (hash mismatch, unsafe format, contract mismatch, leakage, failed technical/business gate). |
| `BLOCKED` | Mandatory evidence is missing; a decision cannot be made. |
| `NEEDS_REVIEW` | No violation or hard gap, but evidence needs human judgement (incomparable evidence, documentation-only metrics, missing calibration diagnostics). |

Precedence is `REJECTED` > `BLOCKED` > `NEEDS_REVIEW` > `ACCEPTED`. An absent
check is never scored as a pass: an unset expected contract, unset dependency
pins, or unset thresholds are recorded as `INFO` (not checked) or `BLOCKER`
(mandatory evidence absent), never as acceptance.

### Model quality

- Aggregate test metrics: accuracy, macro precision, macro recall, macro F1,
  weighted F1 (`REQUIRED_CLASSIFICATION_METRICS` from Chapter 34).
- Per-class precision/recall/F1 and confusion matrix (recorded evidence;
  absence is listed under `missing_evidence`).
- Calibration diagnostics (log-loss, Brier, ECE) when probabilities are exposed.
  Their absence is `NEEDS_REVIEW`; documented-only values are also
  `NEEDS_REVIEW` because they were not verified in MLflow.
- Class imbalance and minority-class performance are recorded as evidence. No
  minority-class floor is invented; a floor must be approved by a stakeholder.

### Reliability

- Artifact SHA-256: expected digest compared with the observed digest. The
  runner can recompute it from the local file with `--verify-artifact-files`
  using the existing `mlops.mlflow.recovery.sha256_file` helper.
- Trusted serialization format: only the configured allowlist (default
  `skops`) is loadable under the existing skops trust policy; `joblib` is
  rejected as pickle-based and outside that policy.
- Model signature / input example: a missing signature is `BLOCKED`.
- Preprocessing contract compatibility and dependency version compatibility
  are checked only against operator-supplied expectations.
- Deterministic inference: a recorded `False` is `REJECTED`.

### Operational quality

- Load time, inference latency, and memory are recorded as evidence and their
  absence is listed as missing; no latency or memory limit is invented.
- Documented error behavior, API compatibility, and aggregate monitoring
  compatibility are checked. Explicit `False` values are `REJECTED`.
- Reports contain only aggregate/contract facts — no ticket payloads, input
  examples, secrets, or credential values.

### Data and evaluation integrity

Reused from Chapter 34 and enforced through
`mlops.evaluation.model_acceptance.evaluate_model_acceptance`:

- `evaluation_split == "test"`;
- protocol frozen before test access;
- exactly one final test evaluation;
- test not used for selection or calibration;
- all five metrics finite and in `[0, 1]`, meeting caller-supplied floors;
- explicit, non-synthetic dataset provenance and version;
- a dataset fingerprint, Git commit SHA, and protocol fingerprint for
  promotion-bound evidence.

Business gates require an approved license/usage right, internal-use-only
scope, privacy review, an approver identity, and an approval reference. None of
these flags is true by default.

Comparison (`compare_candidates`) only groups candidates with test metrics, a
frozen final-test record, and matching dataset/protocol provenance. It declares
no winner. Validation-only numbers are never comparable test evidence.

## Metric definitions

| Metric | Definition used here |
|---|---|
| `accuracy` | correct predictions / total predictions. |
| `precision_macro` | unweighted mean of per-class true positives / (true + false positives). |
| `recall_macro` | unweighted mean of per-class true positives / (true + false negatives). |
| `f1_macro` | unweighted mean of per-class harmonic precision/recall means. |
| `f1_weighted` | support-weighted mean of per-class F1. |
| log-loss | negative mean log probability of the true class. |
| Brier (multiclass) | mean squared distance between predicted probability vector and the one-hot true class. |
| ECE (top label) | binned gap between top-label confidence and top-label accuracy. |
| confusion matrix | per-class counts of predicted vs. actual labels, aggregate only. |

Log-loss, Brier, and ECE for Chapter 33 are **historical documentation values**,
not MLflow-verified metrics and not acceptance evidence.

## Evidence requirements

Mandatory for `ACCEPTED`: available artifact; expected and observed SHA-256;
trusted format; verified signature; declared preprocessing contract matching
the expected contract; recorded dependency versions matching the expected pins;
all five test metrics present and finite; frozen final evaluation with
provenance; explicit approved metric floors; license, scope, privacy, approver,
and approval reference.

Advisory (recorded, never invented): per-class metrics, confusion matrix,
calibration diagnostics, operational measurements, error behavior.

## Candidate comparison

Sources: `docs/mlops/chapter44_model_recovery_report.json`,
`docs/chapter28_tracking_recovery_audit.md`,
`docs/chapter33_calibrated_classifier.md`, `docs/chapter29_execution_record.md`,
and `docs/mlops/chapter44_model_recovery_report.md`. Historical numbers below
were **read from the artifacts**, not re-measured or re-evaluated in this
chapter. Hashes were re-computed read-only on 2026-12-16 and matched the
documented digests.

| Field | A — Chapter 28 TF-IDF / LinearSVC | B — Chapter 33 calibrated LinearSVC | C — Chapter 29 XLM-R |
|---|---|---|---|
| Architecture | Word + char TF-IDF → LinearSVC `C=1.0`, `class_weight=balanced`, word (1,2), char_wb (3,5), `max_iter=1000`, seed 42 | `CalibratedClassifierCV` sigmoid, `ensemble=False`, 5-fold OOF on train; PIIAnonymizer → FeatureUnion(word,char) → LinearSVC | XLM-R (Colab); no run or checkpoint available |
| Preprocessing | Word/char TF-IDF; not loadable under trusted policy; contract not verified | `pii>features>linearsvc>calibrated_cv_sigmoid:v1`, inspected from hash-verified skops | Unavailable; checkpoint lost |
| Training configuration | Chapter 28 store run `a9e270c3…`; split manifest `2aa444e0…`; anonymizer 1.0.0 | Isolated store run `d7d85e5c…`; train-only calibration, `preprocessing_inside_cv=True`; code fingerprint `287d9b74…` | Five Colab epochs; execution record only |
| Validation metrics | acc 0.640000; F1 macro 0.623903; F1 weighted 0.627117 | acc 0.648333; F1 macro 0.617631; F1 weighted 0.624348 | F1 macro 0.6549915; acc 0.6616667 — validation only, unverified in MLflow |
| Test metrics | acc 0.653333; F1 macro 0.632406; F1 weighted 0.646024; precision macro 0.641632; recall macro 0.627953 | acc 0.663333; F1 macro 0.637601; F1 weighted 0.647263; precision macro 0.660644; recall macro 0.634017 | None |
| Artifact format | `joblib` (pickle-based, not trusted) | `skops` (documented trust allowlist) | Missing |
| Artifact SHA-256 | `d4c0818f0be040b731962ab3097d9d57255bc9742f113301f18321ee51387fe5` (re-verified); no separate expected digest recorded | `dd6d000f320ca0a9c7d0ef4b85037d2becbcc4de74fd23f99aea373f69f4efbf` (re-verified; matches documented value) | None |
| Dependency versions | Not recorded in recovery report | Local load: Python 3.14.4, scikit-learn 1.7.2, skops 0.16.0; backend image: Python 3.11.18, same sklearn/skops | None |
| Signature / input example | None | None in recovered `MLmodel` | Not applicable |
| Known limitations | Four historical runs repeat identical test metrics; recovery runs tagged `training` contain test metrics; artifact cannot be safely deserialized | Isolated Registry version absent from the active server; no signature; test result is historical; license unverified | Checkpoint lost; no test metrics; validation numbers are not deployment evidence |
| Acceptance status | `REJECTED` | `BLOCKED` | `BLOCKED` |

XLM-R is **not** the winner: its higher number is validation-only, its
checkpoint is missing, and it has no comparable test evidence. Chapter 33 is
**not** accepted merely because its artifact was recovered: it has no verified
signature, no active Registry version, and no approved business thresholds.

`compare_candidates` found zero comparable groups in the real report: all
candidates lack a frozen final-test evaluation record with approved floors, and
A/B provenance keys differ (A has no code/protocol fingerprint). The generated
report sets `winner_declared: false`.

## Acceptance decisions

From `docs/mlops/chapter45_acceptance_report.json`:

| Candidate | Status | Decisive findings |
|---|---|---|
| A | `REJECTED` | `UNTRUSTED_ARTIFACT_FORMAT`, `EXPECTED_HASH_MISSING`, `MODEL_SIGNATURE_MISSING`, `FROZEN_EVALUATION_MISSING`, `BUSINESS_THRESHOLDS_MISSING` |
| B | `BLOCKED` | `MODEL_SIGNATURE_MISSING`, `FROZEN_EVALUATION_MISSING`, `BUSINESS_THRESHOLDS_MISSING`, `CALIBRATION_DIAGNOSTICS_MISSING`, `DOCUMENTED_ONLY_METRICS` |
| C | `BLOCKED` | `ARTIFACT_UNAVAILABLE`, `REQUIRED_METRICS_MISSING`, `MODEL_SIGNATURE_MISSING`, `BUSINESS_THRESHOLDS_MISSING` |

Summary: `ACCEPTED=0`, `REJECTED=1`, `BLOCKED=2`, `NEEDS_REVIEW=0`.

## Missing information

- No approved numeric floors for accuracy, macro precision, macro recall,
  macro F1, or weighted F1 — to be supplied by the business owner.
- No primary/priority metric and no approved precision/recall trade-off.
- No approved minority-class floor.
- No project-approved preprocessing contract or dependency pin set for the
  runner; compatibility checks are therefore recorded as `INFO`, not passes.
- No verified MLmodel signature or input example for any recovered candidate.
- No frozen final-test evidence record with approved thresholds in the reader.
- No license verification, internal-use approval, privacy review, approver
  identity, or approval reference.
- No active Registry version or Chapter 35 champion promotion for B; C has no
  checkpoint or test metrics.

## Limitations

- The gate inspects recorded evidence and local file bytes only. It cannot
  authenticate an approver, an external approval system, a license, or a
  remote MLflow deployment.
- It does not load any model artifact or deserialize skops/joblib objects; the
  trust verdict comes from the existing recovery/serving policy and recorded
  validation, not from a new evaluation.
- Advisory metrics are reported, not scored against invented thresholds.
- Historical metrics are not new evaluations and cannot establish production
  readiness.
- `ACCEPTED` from this gate is still not a promotion authorization; Chapter 35
  binding and explicit human approval remain mandatory.

## Tests executed and exact results

| Command | Result |
|---|---|
| `.venv\Scripts\python.exe -m pytest -q tests/unit/test_model_acceptance_gate.py` | 20 passed |
| `.venv\Scripts\python.exe -m pytest -q tests/integration/test_model_acceptance_gate_integration.py` | 5 passed |
| `.venv\Scripts\python.exe -m pytest -q tests/unit/test_model_acceptance.py tests/unit/test_acceptance_gate.py` | 26 passed |
| `.venv\Scripts\python.exe -m pytest -q tests/unit tests/integration` | 498 passed, 14 pre-existing MLflow deprecation warnings |
| `ruff check backend ai_engine mlops scripts tests` | All checks passed (Ruff 0.9.4; CI pins 0.14.10) |
| `.venv\Scripts\python.exe -m compileall -q mlops/evaluation/model_acceptance_gate.py scripts/run_model_acceptance_gate.py tests/unit/test_model_acceptance_gate.py tests/integration/test_model_acceptance_gate_integration.py` | exit 0 |

Focused coverage includes: valid synthetic acceptance; missing required
metrics; invalid artifact hash; incompatible preprocessing; incompatible
dependencies; missing signature; missing business thresholds/approvals;
rejected candidate; blocked candidate; incomparable evidence; documented-only
metrics; comparability grouping; report generation; CLI report generation;
artifact hash helper; and loader preservation of null evidence.

## Files created and modified

Created: `mlops/evaluation/model_acceptance_gate.py`,
`tests/unit/test_model_acceptance_gate.py`,
`tests/integration/test_model_acceptance_gate_integration.py`,
`scripts/run_model_acceptance_gate.py`,
`docs/mlops/chapter45_model_acceptance.md` (this file), and
`docs/mlops/chapter45_acceptance_report.json`.

No existing tracked file was modified by this chapter. The pre-existing
untracked Chapter 45 files were preserved. The 25 staged CSV deletions remain
staged and untouched. No `.env`, secret, credential, MLflow run, artifact, or
Docker volume was read for secrets or modified. No training, promotion, alias
change, deployment, commit, or push occurred. Branch `Aziz`, HEAD `6ee9467`.
