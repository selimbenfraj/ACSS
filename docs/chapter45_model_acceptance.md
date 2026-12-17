# Chapter 45 — Model Acceptance Criteria

## Scope and status

This chapter defines what must be true before a classification model can be
**officially accepted**. It does not accept a model, does not supply business
thresholds, and does not promote, register, deploy, or serve anything.

No project-approved business threshold set exists in this repository. Chapter 34
(`mlops/evaluation/acceptance.py`) explicitly requires thresholds from an
authorized caller, and `docs/chapter34_evaluation_acceptance_gate.md` records
that no approved business threshold set exists. Therefore the numeric values
below remain placeholders. Inventing them would be a false approval.

## Technical criteria (already enforced by Chapter 34)

`evaluate_final_test_acceptance` enforces these as code, not as prose:

| Criterion | Required value |
|---|---|
| Evaluation split | `test` |
| Protocol frozen before test access | `true` |
| Final test evaluations | exactly `1` |
| Test used for model selection | `false` |
| Test used for calibration | `false` |
| Metrics present | `accuracy`, `precision_macro`, `recall_macro`, `f1_macro`, `f1_weighted` |
| Metric values | finite, in `[0, 1]` |
| Dataset provenance and version | explicitly supplied |
| Threshold values | caller-supplied, finite, in `[0, 1]` |

A technically passing Chapter 34 decision is **not** official acceptance. It is
one input to the Chapter 45 policy.

## Business criteria (Chapter 45 policy)

`mlops/evaluation/model_acceptance.py` adds an explicit, fail-closed business
layer. `BusinessAcceptanceCriteria` has **no default approvals**: every flag
starts `False`, and an empty or malformed threshold mapping raises `ValueError`.

| Business gate | Required evidence | Current value |
|---|---|---|
| Metric minimums for the five supported metrics | Approved numbers in `[0, 1]` | **NOT PROVIDED** — placeholders only |
| Dataset license / usage rights | Explicit approval by the data owner | Not approved |
| Internal-use-only scope | Explicit approval (redistribution is not approved) | Not approved |
| Privacy / anonymisation review | Explicit review result | Not approved |
| Approver identity | Non-empty identifier | Not supplied |
| Approval reference | Non-empty record reference | Not supplied |
| Dataset provenance | Approved, non-synthetic provenance | No candidate supplies it |
| Threshold binding | Evidence minimums equal approved business minimums | Cannot be checked yet |

Metric floors to be supplied by the business owner (no values are asserted here):

| Metric | Approved minimum |
|---|---|
| `accuracy` | `<à fournir>` |
| `precision_macro` | `<à fournir>` |
| `recall_macro` | `<à fournir>` |
| `f1_macro` | `<à fournir>` |
| `f1_weighted` | `<à fournir>` |

`evaluate_model_acceptance` combines the Chapter 34 decision with these gates.
It returns `ModelAcceptanceDecision(accepted, reasons, evaluation)`; it has no
Registry client and cannot change an alias. Synthetic provenance is rejected.
Missing evidence produces `accepted=False` with explicit aggregate reasons.

## Evidence binding required for the next chapter

Acceptance alone is not a promotion authorization. Chapter 46 must still bind
the decision to one exact model version and one exact evaluation:

- canonical, positive Registry version that exists and is `READY`;
- `FINISHED` evaluation run whose tags and `test_*` metrics match the decision;
- dataset fingerprint, Git commit SHA, and protocol fingerprint that agree
  across the evidence, the version, and the promotion request;
- explicit human `APPROVED` decision bound to the evaluation fingerprint;
- trusted, hash-verified artifact and a serving contract that passes validation.

These checks already exist in Chapter 35 (`mlops/mlflow/promotion.py`). Chapter
45 adds no shortcut around them.

## Assessment of recovered candidates (Chapter 44 evidence)

| Candidate | Acceptance status | Blocking reasons |
|---|---|---|
| A — Chapter 28 TF-IDF / LinearSVC | **Not accepted** | joblib artifact not safely deserializable; no signature; no approved metric floors; failure to meet acceptance evidence requirements |
| B — Chapter 33 calibrated LinearSVC | **Not accepted** | no signature or input example; isolated Registry version absent from the active server; only synthetic inference validated; no approved metric floors, license, privacy, or approver |
| C — Chapter 29 XLM-R | **Not accepted** | checkpoint missing; no test metrics; validation-only historical numbers are not acceptance evidence |

**Conclusion: no ACSS model is officially accepted by this chapter.**

## Tests executed and exact results

| Command | Passed | Failed | Skipped |
|---|---:|---:|---:|
| `python -m pytest -q tests/unit/test_model_acceptance.py tests/unit/test_acceptance_gate.py` | 26 | 0 | 0 |
| `python -m pytest -q tests/unit` | 440 | 0 | 0 |
| `ruff check backend ai_engine mlops scripts tests` | all checks passed | 0 | 0 |
| `python -m compileall -q mlops/evaluation/model_acceptance.py tests/unit/test_model_acceptance.py` | exit 0 | 0 | 0 |

The new tests use explicitly synthetic fixtures, not business thresholds. They
cover fail-closed defaults, absent/invalid threshold policy, a complete
synthetic acceptance case, a failed technical gate, threshold mismatch, and
synthetic-provenance rejection.

## Limitations and next input required

- Numeric thresholds, the priority metric, and the precision/recall trade-off
  must be supplied by the business owner before any decision can be positive.
- License, internal-use, privacy, approver, and approval reference are flags
  supplied by callers; this repository cannot authenticate an approver or an
  external approval system.
- No model was accepted, promoted, registered, deployed, or served. Chapter 46
  has not started and will require explicit user approval.
- No `.env`, secret, MLflow run, artifact, or Docker volume was modified. The
  25 staged CSV deletions remain staged; branch `Aziz`, HEAD `6ee9467`, no
  commit or push.
