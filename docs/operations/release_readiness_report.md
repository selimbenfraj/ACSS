# Release readiness report

Generated (UTC): `2026-12-16T17:03:55.261841+00:00`

**Release status: BLOCKED**

This report distinguishes local development validation from production
validation. Passing local tests does not establish production readiness.

| Check | Status | Detail |
|---|---|---|
| python_dependencies | PASS | all required Python packages are importable |
| backend_tests | PASS | 541 passed, 14 warnings in 130.34s (0:02:10) |
| frontend_tests | PASS | Duration  6.41s (transform 305ms, setup 342ms, collect 951ms, tests 3.65s, environment 750ms, prepare 242ms) |
| frontend_build | PASS | production build completed |
| lint | PASS | Ruff reported no violations |
| openapi | PASS | 13 routes generated |
| compose_config | PASS | services, volumes and secret contract are valid |
| documentation | PASS | 9 required documents present |
| model_acceptance | FAIL | no ACCEPTED candidate (summary: {"ACCEPTED": 0, "BLOCKED": 2, "NEEDS_REVIEW": 0, "REJECTED": 1}) |
| registry_state | FAIL | no promoted champion version; production serving must fail closed |
| artifact_integrity | WARN | verified: B; unverifiable: A (no expected digest recorded), C |
| security | PASS | no tracked .env, no template secrets, constant-time key check |
| dependency_vulnerability_reporting | WARN | pip-audit is not installed; run it in CI before release approval |
| production_configuration | WARN | operator-supplied production values and approvals are outside the repository |

## Blocking conditions

A release is BLOCKED when no model is accepted, no champion exists, security checks fail, configuration is missing, critical tests fail, artifact integrity cannot be established, or an approval is missing. This run reports the exact check statuses above.

No deployment, promotion, Registry mutation, secret rotation, image push, or artifact publication was performed to produce this report.
