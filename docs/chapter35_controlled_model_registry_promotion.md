# Chapter 35 — Controlled Model Registry Promotion

## Scope and current status

Chapter 35 connects the Chapter 34 final-test Acceptance Gate to a deliberately
explicit MLflow Registry alias transition. It implements the control path and
isolated synthetic tests; it does not promote or approve an actual ACSS model.
No remote tracking store is configured or contacted by this workflow.

The legacy `mlops.mlflow.registry.promote_model` entry point fails closed.
Synthetic tracking can register a model version, but it no longer assigns the
`candidate` alias automatically. Existing Registry versions and aliases are
historical records and are not rewritten by this change.

## Eligibility and decision binding

`mlops.mlflow.promotion.PromotionRequest` names one registered model, canonical
positive version, evaluation run, acceptance decision, dataset fingerprint,
full Git commit SHA, protocol fingerprint, and requested alias. The
`evaluation_fingerprint` function hashes those facts together with the
metrics, metric floors, provenance, and protocol state.

Before any alias transition, `promote_approved_version` revalidates:

- The Chapter 34 decision recomputes to the same accepted result.
- The evaluation is exactly one frozen `test` evaluation, with no test-set
  selection or calibration.
- Required metrics are finite and in range, and the supplied minimums pass.
- The exact Registry version exists, is `READY`, and points to the evaluation
  source run.
- The evaluation run is `FINISHED`; its tags and test metrics agree with the
  request and the registered version's provenance tags.
- The supplied approval binds the exact model/version/run/fingerprint,
  acceptance result, target alias, and previously observed alias version.

Missing, inconsistent, or rejected evidence fails closed. Synthetic
provenance cannot set `champion`. No default alias, latest version, or
fallback model is selected.

## Approval records and transition history

`HumanApproval` requires an approver identifier, explicit `APPROVED` or
`REJECTED` decision, reason, timezone-aware timestamp, and the bound promotion
fields. `record_human_approval` stores a content-addressed approval tag and a
decision history tag without changing aliases. This records what the caller
asserted; it does not authenticate the approver or prove that an external
business approval process occurred.

An approved transition writes a `PREPARED` history event, rechecks the model
version and observed alias, performs the alias operation, then writes a
`COMPLETED` event. Errors after preparation are recorded as failed/unknown
where possible and are propagated. MLflow alias and tag calls are not
transactional: a client or server failure can leave partial state. Before a
retry, inspect the current alias and version history; do not infer success
from a `PREPARED` record alone.

Rollback remains explicit through `registry.rollback_champion`. It requires a
ready older version with a recorded completed champion-promotion event, an
existing champion alias, and a non-empty reason. It preserves model versions
and appends rollback history. Alias and tag changes are still not atomic.

## Safe test workflow

`tests/unit/test_controlled_registry_promotion.py` uses a fake in-memory
Registry client and synthetic evidence. Registry integration tests use
temporary local stores. Tests cover positive explicit promotion, rejected
approval, eligibility metadata mismatch, absent and non-ready versions,
approval binding, synthetic champion rejection, race rechecks, and rollback
history. They do not modify the shared `.mlflow` store, create real approvals,
or assert that synthetic scores are business thresholds.

Run the focused checks locally:

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests/unit/test_controlled_registry_promotion.py `
  tests/unit/test_acceptance_gate.py `
  tests/unit/test_classification_registry.py `
  tests/unit/test_mlflow_tracking.py `
  tests/unit/test_synthetic_classification_tracking.py
```

## Activation boundary and limitations

The repository has no project-approved production metric floors, authenticated
approval service, or production promotion authorization. Synthetic evaluation
cannot qualify a model for production. A real champion transition remains
blocked until the data owner and business owners authorize the evaluation,
approve thresholds and protocol, and supply a verifiable approval process.
No such approval is created by this chapter.
