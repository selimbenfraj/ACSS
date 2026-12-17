# Chapter 46 — Controlled Champion Promotion

## Scope and outcome

This chapter implements a controlled, auditable promotion and rollback workflow.
It does **not** promote anything. No real Registry client is constructed by the
implementation, no alias was changed, no model version was created or deleted,
and no model was trained, downloaded, deployed, or served.

Chapter 45's acceptance report
(`docs/mlops/chapter45_acceptance_report.json`) records `ACCEPTED=0`,
`BLOCKED=2`, `REJECTED=1`, `NEEDS_REVIEW=0`. Therefore no candidate is eligible.
The exact authorization checkpoint is recorded in
`docs/mlops/chapter46_promotion_checkpoint.json`.

## Promotion workflow

Implementation: `mlops/mlflow/champion_promotion.py`. It wraps the existing
evaluation-bound Chapter 35 API (`mlops/mlflow/promotion.py`) and Registry
helpers without bypassing them.

1. **Bind one exact candidate.** `ChampionCandidate` names a registered model,
   a canonical positive version, an acceptance-report reference, a Chapter 34
   `FinalEvaluationDecision`, a run ID, three fingerprints, and a SHA-256.
2. **Validate eligibility** (`ChampionCandidate.validate`): acceptance status
   must be `ACCEPTED`; the bound evaluation must pass; the artifact digest must
   match (optionally recomputed from a file); the signature, model contract and
   dependency compatibility must be verified. No metric is recomputed and no
   model is loaded.
3. **Plan without mutation** (`ChampionPromotionService.plan`): computes the
   evaluation fingerprint, reads the current champion alias, and returns the
   exact proposed alias change. No latest-version selection occurs.
4. **Require explicit authorization** (`PromotionAuthorization`): `confirm=True`
   plus a non-empty approver, reason, and approval reference. Missing
   confirmation raises `PromotionAuthorizationError` before any mutation.
5. **Guard concurrency**: the alias is re-read and compared with the planned
   previous champion. A changed alias aborts with `PromotionValidationError`.
6. **Apply once** via `promotion.promote_approved_version`, which revalidates
   the exact version, run, tags and metrics, writes approval/history tags, and
   rechecks the alias before the transition.
7. **Verify after promotion** by resolving the alias again, then write a
   path-free `PromotionAuditReport` (`acss.champion.audit.<digest>.completed`).
   A failed transition writes a `.failed` audit event and re-raises.

The service requires an injected client; it never calls `MlflowClient()` itself.
This is what keeps tests and this chapter away from the real Registry.

## Eligibility rules

A promotion is attempted only when all of the following hold:

- Chapter 45 status is exactly `ACCEPTED` (`BLOCKED`, `REJECTED`, and
  `NEEDS_REVIEW` are all ineligible);
- an explicit registered model name and canonical positive version are given;
- expected and observed artifact SHA-256 digests match;
- the bound Chapter 34 decision passed and fingerprints agree;
- signature, contract, and dependency checks are verified;
- explicit human authorization was supplied.

`promote_from_acceptance_report` reads candidate statuses from a Chapter 45
report and promotes only candidates mapped to an exact `ChampionCandidate`.
When no candidate is accepted it raises `NoEligibleCandidateError` and performs
no mutation. It never guesses a model by name, alias, or latest version.

## Authorization requirements

`PromotionAuthorization` has `confirm: bool = False` by default. A real call
must set `confirm=True`, identify an approver, give a reason, and supply an
approval reference. Values are checked with the existing safe-metadata helper,
so credentials and payload-like strings are rejected. No approval is implied by
an accepted Chapter 45 report; Chapter 45 explicitly stops short of promotion
authorization.

## Alias behavior

- The current `champion` alias is read before the plan and again before the
  transition and after promotion.
- The concrete previous champion version is preserved in the plan, audit
  report, status view, and Chapter 35 history tags.
- An existing champion is not deleted; it is simply displaced and remains
  available as a rollback target.
- No alias change occurs when validation or authorization fails.
- The API exposes status only; there is no write route for promotion or
  rollback. Real mutations must be authorized out of band.

## Rollback procedure

`plan_rollback` validates an older target without mutation: it must exist, be
`READY`, have a completed champion promotion record, have a verified artifact
and compatibility, be older than the current champion, and be distinct from it.
`rollback` then requires explicit authorization, re-checks that the alias still
points at the planned current champion, applies the alias transition to the
exact older version, verifies the alias, and writes a rollback audit event with
reason, timestamp, approver, and restored version. No model version is deleted.
Failed rollback checks leave the alias untouched.

## Audit trail

Two tag families are written only on successful or failed mutation paths:
Chapter 35's `acss.promotion.approval.*` / `acss.promotion.history.*` and this
chapter's `acss.champion.audit.<digest>.completed|failed`. `audit_history`
reads these events for an exact version. `PromotionAuditReport.to_dict()`
produces a JSON-safe record containing action, status, model name/version,
previous and new versions, reason, approver, approval reference, acceptance
report reference, artifact integrity, and timestamp — no filesystem paths,
MLflow URIs, secrets, or ticket text.

## API integration

New read-only endpoint: `GET /api/v1/promotion/status`, registered in
`backend/app/main.py`. Its contract is
`backend/app/schemas/promotion.py::PromotionStatusResponse` and appears in
FastAPI's generated OpenAPI. It uses the same monitoring-key authentication as
other read-only aggregate endpoints. A service is injected via
`app.state.champion_promotion_service`; when absent the response reports
`available=false` with null details. The endpoint never constructs a Registry
client and never exposes internal paths.

## Failure scenarios

| Scenario | Behavior |
|---|---|
| Missing or non-`ACCEPTED` acceptance report | `PromotionValidationError` / `NoEligibleCandidateError`; no alias change |
| Invalid artifact hash | Ineligible candidate; no alias change |
| Missing signature / incompatible contract or dependencies | Ineligible candidate; no alias change |
| Missing model version or non-canonical version | Validation error; no alias change |
| Existing champion | Recorded as `previous_version`; not silently discarded |
| Alias update failure | `.failed` audit event; alias unchanged; exception propagated |
| Concurrent alias change | Aborts before mutation when the planned snapshot no longer matches |
| Failed rollback | Validation error; alias unchanged |
| No accepted candidate | `NoEligibleCandidateError`; no promotion, no audit tag |

Known limitation: MLflow's alias API has no native compare-and-swap operation.
Concurrency safety is implemented by re-reading the alias immediately before
the transition and verifying it afterward; this reduces but cannot eliminate a
race in a non-transactional external Registry.

## Tests executed and exact results

| Command | Result |
|---|---|
| `.venv\Scripts\python.exe -m pytest -q tests/unit/test_champion_promotion.py` | 24 passed |
| `.venv\Scripts\python.exe -m pytest -q tests/integration/test_champion_promotion_api.py` | 3 passed |
| `.venv\Scripts\python.exe -m pytest -q tests/unit/test_champion_promotion.py tests/integration/test_champion_promotion_api.py tests/unit/test_controlled_registry_promotion.py tests/unit/test_trusted_model_lifecycle.py` | 87 passed |
| `.venv\Scripts\python.exe -m pytest -q tests/unit tests/integration` | 525 passed, 14 pre-existing MLflow deprecation warnings |
| `ruff check backend ai_engine mlops scripts tests` | All checks passed (Ruff 0.9.4; CI pins 0.14.10) |
| `.venv\Scripts\python.exe -m compileall -q mlops/mlflow/champion_promotion.py backend/app/api/v1/promotion.py backend/app/schemas/promotion.py backend/app/main.py tests/unit/test_champion_promotion.py tests/integration/test_champion_promotion_api.py` | exit 0 |

All tests use in-memory fake clients or FastAPI dependency injection. No real
Registry, model version, alias, tracking store, dataset, artifact, Docker
volume, `.env`, or secret was read for credentials or modified.

## Authorization checkpoint (STOP)

| Item | Value |
|---|---|
| Eligible candidate model name | **None** |
| Eligible candidate version | **None** |
| Acceptance report reference | `docs/mlops/chapter45_acceptance_report.json` (`ACCEPTED=0`) |
| Current champion | None — Chapter 44/45 evidence: 0 registered models, no champion alias |
| Proposed alias change | None — no candidate to promote |
| Rollback plan | Conditional; no promotion occurred, so no previous champion to restore |
| Real Registry mutation | **Not performed** |

Work stopped before any real Registry mutation. Explicit user authorization is
required before a concrete version can be promoted or rolled back.

## Files created and modified

Created: `mlops/mlflow/champion_promotion.py`,
`backend/app/api/v1/promotion.py`, `backend/app/schemas/promotion.py`,
`tests/unit/test_champion_promotion.py`,
`tests/integration/test_champion_promotion_api.py`,
`docs/mlops/champion_promotion.md` (this file), and
`docs/mlops/chapter46_promotion_checkpoint.json`.

Modified only by adding the read-only router import and registration in
`backend/app/main.py`; prior content was preserved. The 25 staged CSV deletions
and all pre-existing staged/unstaged changes remain untouched. Branch `Aziz`,
HEAD `6ee9467`; no commit, push, reset, clean, or history rewrite.
