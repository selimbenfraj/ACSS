# Model rollback runbook

## Scope

Rollback is a controlled Registry alias operation implemented in
`mlops/mlflow/champion_promotion.py`. It never deletes a model version. There is
currently **no promoted champion**, so rollback is unavailable and its plan
reports `available: false`.

## Champion verification

- `GET /api/v1/promotion/status` returns the current champion's concrete
  version, promotion timestamp, acceptance report reference, artifact integrity,
  previous champion, and rollback availability.
- Verify `ChampionPromotionService.audit_history(model_name, version)` for the
  exact version; the audit report contains no filesystem paths or secrets.
- Serving verification (`verify_promoted_champion_for_serving`) requires a
  completed Chapter 35 promotion record, matching fingerprints, and an
  approved human approval bound to that exact evaluation.

## Rollback eligibility

`plan_rollback` requires all of:

- a concrete older version that exists and is `READY`;
- a recorded completed champion promotion on the target version;
- verified target artifact and compatibility;
- a distinct, older version than the current champion;
- an explicit reason and explicit human authorization at execution time.

Failed checks leave the alias untouched and produce no rollback audit event.

## Rollback procedure

1. Build the plan with the exact model name, older target version, reason,
   `artifact_verified=True`, and `compatibility_verified=True`.
2. Review `RollbackPlan.to_dict()` — it lists current champion, target, reason,
   timestamp, and all checks.
3. Obtain explicit `PromotionAuthorization(confirm=True, approver, reason,
   approval_reference)`. No approval is implied by an accepted evaluation.
4. Execute `ChampionPromotionService.rollback(plan, authorization)`. The alias
   is re-read before the transition; a changed alias aborts the rollback.
5. Confirm the alias resolution and the recorded rollback audit event.

## Post-rollback validation

- Re-check `GET /api/v1/promotion/status`; the restored version must be the
  concrete champion.
- Confirm backend readiness and a single synthetic classification request.
- Confirm monitoring records only aggregate model identity and latency.
- Never delete the displaced version; it remains available for investigation.
