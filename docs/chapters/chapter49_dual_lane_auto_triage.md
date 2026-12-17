# Chapter 49 - Dual-Lane Support & Intelligent Auto-Triage

## Scope and current status

Chapter 49 connects the internal employee IT and external customer support lanes to the existing ticket service. It provides category, priority, routing and sentiment recommendations; persistence; human review; aggregate monitoring; and the React ticket workflow. Outputs remain recommendations until a human decision is recorded.

```mermaid
flowchart LR
  UI[React ticket UI] --> API[FastAPI ticket API]
  API --> TRI[TriageOrchestrator]
  TRI --> CAT[Category provider]
  TRI --> PRI[Versioned priority rules]
  TRI --> ROUTE[Versioned routing rules]
  TRI --> SENT[Local sentiment provider]
  API --> REPO[TicketRepository]
  REPO --> DB[(Application ticket database)]
  API --> MON[Aggregate-only monitoring]
```

The API is under `backend/app/api/v1/tickets.py`; orchestration is in `backend/app/services/ticket_triage.py`; storage is implemented by `backend/app/repositories/ticket_repository.py` and models in `backend/app/models/ticket.py`. The frontend workflow is `frontend/src/features/tickets/TicketsPage.tsx`.

## Lanes, endpoints, and safety

Lanes are `INTERNAL_IT` and `EXTERNAL_CUSTOMER`. The ticket endpoints create/list/get/update tickets, request triage, and persist agent decisions. `POST /api/v1/ai/classify` retains its separate Chapter 30 contract. Ticket-content persistence is required by the service; ticket bodies are not added to aggregate monitoring or ticket event metadata. PII redaction precedes rule and sentiment processing, but does not establish complete anonymization of stored ticket content.

Development access uses a declarative agent reference, not authenticated identity. Ticket routes stay unavailable in staging/production until a real authentication and authorization provider is configured. Monitoring responses contain aggregates, not ticket text.

## Category recommendations

### External customer lane: Chapter 33 candidate

The explicit `development_candidate` mode loads only the exact local `selected_pipeline.skops` artifact and requires its configured SHA-256. It is development-only, does not write to MLflow or the Registry, and cannot serve as a production champion. It refuses symlinks and verifies artifact hash, sidecar provenance, dependency versions, preprocessing, labels, calibration protocol and the exact skops trusted-type allowlist before loading. Load errors fail closed; there is no dummy fallback.

The recovered local candidate is `acss-classification-chapter33-calibrated-local`, local version `local-1`, LinearSVC with sigmoid calibration, source run `d7d85e5c50c044c79d08c8d14bb1422e`, dataset version `kaggle-v8-derived-splits-v1`, and PII anonymizer `1.0.0`. Artifact SHA-256: `dd6d000f320ca0a9c7d0ef4b85037d2becbcc4de74fd23f99aea373f69f4efbf`. It applies only to `EXTERNAL_CUSTOMER` and English (`en`). `confidence` is the maximum output of `predict_proba`; `confidence_calibrated=true` records the train-only sigmoid calibration procedure, not proof of empirically good calibration.

Local development configuration uses `ACSS_ENVIRONMENT=development`, `ACSS_CLASSIFIER_MODE=development_candidate`, `ACSS_CANDIDATE_MODEL_PATH`, `ACSS_CANDIDATE_MODEL_SHA256`, `ACSS_CATEGORY_MODEL_LANES=EXTERNAL_CUSTOMER`, and `ACSS_CATEGORY_MODEL_LANGUAGES=en`. The external artifact path must be supplied by the operator and is not copied into Git.

Historical Chapter 33 final-test metrics, already recorded after one frozen test evaluation, are: accuracy `0.663333`, macro-F1 `0.637601`, weighted-F1 `0.647263`, macro precision `0.660644`, and macro recall `0.634017`. They were not recomputed in Chapter 49, are not Chapter 49 evaluation results, and do not satisfy a business acceptance gate. No acceptance thresholds have been invented. The Kaggle Version 8 license remains `UNKNOWN / UNVERIFIED`; redistribution is `NOT APPROVED`.

### Internal IT lane: taxonomy rules

No suitable trained internal IT classifier was found. `InternalCategoryPolicy` (`acss_internal_taxonomy_rules`, `0.1.0-dev`) therefore provides transparent English/French taxonomy hints for `Incident`, `Request`, `Problem`, and `Change`. It is rule-based, not a trained model. A unique match is returned with status `UNCERTAIN`, no confidence, provider/version metadata, and `release_status=development_rule_based`. Multiple conflicting matches or unsupported language yield no category. Agent confirmation is mandatory. The language list is controlled by `ACSS_TRIAGE_CATEGORY_RULE_LANGUAGES` and defaults to `en,fr`.

The candidate model never handles internal IT tickets. The internal rule policy does not silently fall back to or impersonate the candidate model.

## Sentiment

`VaderSentimentProvider` uses local `vaderSentiment` 3.3.2. It supports English only (`en`, including language tags with an English base). Its documented compound-score decision thresholds are `>= 0.05` positive, `<= -0.05` negative, otherwise neutral. The compound score is not returned as a probability; confidence remains `null`. Missing or failed provider output becomes `UNKNOWN`/`UNAVAILABLE` and does not fabricate a neutral result.

French, Arabic, and Tunisian dialect sentiment are unsupported. Synthetic functional fixtures verify execution only; no labeled ACSS sentiment dataset was found to measure statistical quality. Sentiment must not independently determine priority.

## Priority and routing

`PriorityPolicy` (`acss_explicit_impact_rules`, `0.2.0-dev`) and `RoutingPolicy` (`acss_dual_lane_keyword_routing`, `0.3.0-dev`) are versioned development rules, not ML models or business-approved policies. Both support configured English/French language coverage; unsupported language produces an explicit unsupported result. Priority considers explicit security/outage/urgency cues and affected-user counts; negative sentiment is not an input. Results remain `UNCERTAIN` for agent review.

Routing uses lane-specific keyword rules and may use `ACSS_ROUTING_CATEGORY_TEAM_MAP` (JSON lane/category-to-allowed-team mapping). Rule fingerprints include configured languages and category mapping. Conflicts or missing routes remain unresolved for manual assignment. No policy threshold or mapping is represented as business approval.

## Persistence and migrations

Alembic revision `0001_ticket_schema` creates the ticket, triage, human-decision, and event tables with indexes, foreign keys and idempotency constraints. `scripts/bootstrap_ticket_db.py --apply` applies migrations explicitly; `--check` verifies the schema revision. The bootstrap refuses partial or unversioned existing databases and does not auto-stamp them. Isolated SQLite tests cover empty upgrade, repeat upgrade, and preservation of a synthetic row. No persistent ACSS database has been migrated as part of this completion.

Development SQLite uses `ACSS_TICKETS_SQLITE_PATH`. Staging/production runtime and migrations use distinct file-backed settings: `ACSS_TICKETS_DATABASE_URL_FILE` and `ACSS_TICKETS_MIGRATION_DATABASE_URL_FILE`. The secret files must be provisioned outside the repository. The target must be a dedicated PostgreSQL application database, separate from MLflow. The current Compose stack does not provision this application database or its secret files; live PostgreSQL compatibility and role permissions remain unverified. No existing `.env` or MLflow credentials were changed.

## Human review, events, monitoring, and UI

A triage record preserves the original recommendation. Accept, reject, and override decisions are stored separately; overrides retain the original value, final value, reason, and declared agent reference. Decisions are not automatically treated as ground-truth training labels. Monitoring exposes aggregate counts, latency, recommendation status and override/review rates without ticket content.

The React interface displays lane, category, priority, route, sentiment, provider/model provenance, confidence where meaningful, candidate/rule status, unsupported/unavailable states, manual-review requirement, and human-approved values. The category UI differentiates the trained candidate from internal taxonomy rules. Authentication and the multi-role portal remain future work (Chapter 52).

## Synthetic end-to-end demonstration

The six scenarios were run through the real `TriageOrchestrator`, local candidate loader where applicable, `TicketRepository`, and an isolated in-memory SQLite database upgraded with the Chapter 49 Alembic migration. All text was synthetic; no demo phrase is embedded in production implementation.

| Scenario | Category | Priority | Routing | Sentiment | Persistence / review |
|---|---|---|---|---|---|
| A - Internal VPN outage | `Incident`, `UNCERTAIN`, internal taxonomy rules v0.1.0-dev | `HIGH`, rules v0.2.0-dev | `IT_NETWORK`, rules v0.3.0-dev | `NEGATIVE`, VADER 3.3.2 | Persisted; human review required |
| B - External duplicate payment | `Request`, candidate `local-1`, observed confidence 0.646935 | `MEDIUM`, rules v0.2.0-dev | `CUSTOMER_BILLING`, rules v0.3.0-dev | `NEGATIVE`, VADER 3.3.2 | Persisted; human review required |
| C - Negative customer complaint | `Incident`, candidate `local-1`, observed confidence 0.614941 | `MEDIUM`, rules v0.2.0-dev | Unresolved, manual routing | `NEGATIVE`, VADER 3.3.2 | Persisted; human review required |
| D - French internal network issue | `Incident`, `UNCERTAIN`, internal taxonomy rules v0.1.0-dev | `HIGH`, rules v0.2.0-dev | `IT_NETWORK`, rules v0.3.0-dev | `UNKNOWN`/unavailable for French | Persisted; human review required |
| E - Classifier unavailable | `UNAVAILABLE`, no fabricated category | Other capabilities remain independent | Manual as applicable | N/A to category fallback | Persisted; human review required |
| F - Human override | Original priority `HIGH` preserved | Final human value `MEDIUM`; reason persisted | N/A | N/A | Override event and decision persisted |

These are functional demonstrations, not quality metrics. For B and C the confidence shown is an inference output, not evidence of task accuracy. No real dataset row was loaded and no test split was re-evaluated.

## Validation

- Backend `tests/unit` and `tests/integration`: **576 passed, 1 skipped**, 42 dependency deprecation warnings. The skipped test requires a local Chapter 44 report that is absent. Pytest also emitted a Windows `PermissionError` from its temporary-directory cleanup callback after the tests passed; no test failed from it.
- Focused ticket domain and API regression tests: **28 passed**.
- Frontend Vitest: **18 passed**; production build and ESLint passed.
- Ruff on `backend ai_engine mlops scripts tests`: passed.
- Python compileall on `backend ai_engine mlops scripts`: passed.
- Both staged and unstaged `git diff --check`: passed.
- MLflow tests used isolated temporary SQLite stores. Chapter 49 did not write to the historical local MLflow store, contact DagsHub, register a model, create aliases, or promote a champion.
- No training, external model/data download, Docker operation, or persistent PostgreSQL migration was performed.

## Production blockers and next chapter

Production remains **BLOCKED**: no Chapter 45 business acceptance, approved metric floors, verifiable human approval, or champion; dataset license remains unverified and redistribution is not approved; authenticated agent authorization and retention/encryption controls are not provisioned; dedicated application PostgreSQL and production secret files are not provisioned or live-tested; sentiment quality is not measured on approved labels; priority/routing policies remain development-only.

Chapter 49 development functionality is **COMPLETE for the implemented English/French rules and English external-customer candidate scope**. It is not production-ready. Chapter 50 may proceed to the next planned capability only with its own data/governance constraints; RAG is not included here.
