# Registry Reliability and Serving Readiness

## Scope and trust boundary

This document describes the existing MLflow 3 Registry helpers and the
classification resolver added for controlled, synthetic validation. Registry
tests use temporary SQLite databases and generated data. They do not access
ACSS CSV files or `data/splits/`. No shared Registry state, champion alias,
promotion, or approval record is created by these tests.

The loading policy uses MLflow's `skops` serialization. The classification
tracking adapter explicitly trusts only
`ai_engine.classification.pii.anonymizer.PIIAnonymizer`. Other custom Python
types are not allowlisted and must be rejected by `skops` until reviewed. The
loaded artifact must contain the complete sklearn pipeline and its PII step;
Registry metadata and the loaded transformer's version are both checked.
Artifacts must not include source rows or input examples. This policy reduces
the serialization trust boundary; it does not prove that training data or
vocabulary are free of every sensitive value.

## Registration semantics

`register_run_model(run_id, model_name, minimums=..., tags=None,
await_registration_for=300)` validates metrics from the source run, requires
one READY MLflow logged model named `model`, and registers its `models:/<id>`
URI. It copies available provenance metadata and records the source run,
logged-model ID, validation metric snapshot, and initial `Staging` lifecycle
tag. Registration does not assign an alias.

Registration is sequentially idempotent for one model name and source run. A
retry returns the existing version only when its source run, logged-model URI,
metadata, and recorded validation metrics match. Missing metadata tags can be
repaired after an interrupted tag-writing phase. A conflicting or ambiguous
version fails clearly; existing versions are never overwritten. A matching
version that is not READY must finish registration before a retry can recover
it. `await_registration_for` controls MLflow's wait, not an application-level
polling guarantee.

This is not a cross-process idempotency guarantee. MLflow does not provide an
atomic uniqueness key for `(registered model, source run)` through this helper.
Two concurrent callers can both pass the pre-check and create duplicate
versions. If that occurs, retries stop and require manual reconciliation;
there is no distributed lock or automatic deletion.

## Partial states and recovery

Registry operations are not transactional:

- A version can be created before all provenance and lifecycle tags are
  written. Retrying the same source run repairs missing tags if the stored
  identity and metadata match.
- A failure while writing conflicting metadata leaves a registered version
  that must be inspected; the helper will refuse to silently overwrite it.
- Alias assignment and lifecycle-tag synchronization are separate requests.
  If alias assignment succeeds and tag updates fail, aliases may be correct
  while lifecycle tags are stale. Retry the explicit operation or reconcile
  lifecycle tags from the current `candidate` and `champion` aliases.
- Champion approval reference tagging and alias assignment are also separate.
  The helper requires a non-empty reference for champion promotion, but it
  cannot authenticate who approved it or whether the referenced approval is
  valid.

Recovery procedure: inspect the model versions, source run IDs, logged model
IDs, tags, and aliases; retry only with the same identity and intended values;
stop for manual reconciliation when source, metrics, provenance, or aliases
conflict. Never delete a version to conceal an incomplete operation.

## Alias and rollback behavior

`promote_model` accepts only the explicit `candidate` or `champion` alias.
Promotion rechecks stored metrics against caller-supplied thresholds. Champion
promotion rejects synthetic provenance and requires matching source-run
provenance plus an approval reference. It writes that reference, assigns the
alias, then synchronizes lifecycle tags; these steps are not atomic. Training
and registration do not promote automatically.

`rollback_champion` requires an existing champion, a READY target with stored
validation metrics, and a target version older than the current champion. It
records a rollback intent before changing the alias, then syncs lifecycle tags,
records the reason, and removes the intent. If a later step fails, retrying
with the same target and reason can finish the recorded operation when the
champion still points to its recorded source or target. An unexpected alias
change or a different pending intent fails for manual reconciliation. Version
history is retained. Alias and tag calls remain non-transactional, so rollback
does not provide database-level atomicity or distributed concurrency control.

The rollback tests simulate alias state in memory. They verify retry and
history behavior without creating any real champion alias, including in a
temporary MLflow store.

## Explicit model resolution

`mlops.mlflow.serving.resolve_classification_model` requires exactly one of
`version=` or `alias=`. An alias is resolved only when explicitly named; there
is no implicit champion-to-candidate fallback. It requires a READY version,
source run ID, dataset provenance, model family, and anonymizer version. The
source run provenance must match the version metadata. The loaded object must
be a complete sklearn `Pipeline` with a trusted `PIIAnonymizer`, and both
Registry and pipeline anonymizer versions must match the expected version.

Synthetic provenance is refused by default. Controlled tests must pass
`allow_synthetic=True`; that option is for testing and does not indicate
production approval. `predict_resolved_model` does not log input and replaces
prediction exceptions with a generic error message.

## Readiness gaps

- The approval reference is traceable metadata, not authenticated approval.
- There is no distributed registration lock or atomic alias-plus-tag update.
- The code does not provide production serving infrastructure, authorization,
  request logging policy, health checks, rollout controls, or operational
  monitoring.
- Compatibility and security of artifacts across deployment environments
  still require controlled testing.
- Synthetic runs establish software behavior only; they are not evidence of
  ACSS business quality or real-data privacy coverage.
- Real-data use remains subject to documented data-owner authorization,
  retention/deletion rules, access controls, and approved acceptance criteria.
