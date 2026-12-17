# Monitoring runbook

## Endpoints

All endpoints are read-only and mounted under `/api/v1/monitoring`:

| Endpoint | Purpose |
|---|---|
| `GET /summary` | Process counters, latency percentiles, model load status, confidence histogram. |
| `GET /requests` | Aggregate request rows for a bounded time window. |
| `GET /latency` | Request and prediction latency percentiles. |
| `GET /models` | Per-model prediction counts, class counts, error rates, latency. |
| `GET /predictions` | Aggregate predicted-label timeline. |
| `GET /errors` | Aggregate error counts by type and endpoint. |
| `GET /health` | Monitoring storage status. |

`GET /api/v1/promotion/status` reports champion identity and rollback readiness.

## Authentication

Monitoring endpoints use `X-ACSS-Monitoring-Key`. In development, no key is
required unless one is configured. In staging/production the key is mandatory
(503 when absent) and compared with `hmac.compare_digest` (401 when invalid).
Never print or store the key; it is supplied by the operator.

## Metrics interpretation

- `counter_scope: process_local`: counters reset on process restart.
- `storage_status`: `available`, `degraded`, or `stopped`; `degraded` means
  aggregate writes failed and events may have been dropped.
- `model_load_status`, `model_load_failures`: failed loads are recorded with a
  generic `MODEL_LOAD_ERROR` type, never with paths or exception text.
- `confidence_histogram`: bounded buckets `0.0-0.5`, `0.5-0.75`, `0.75-0.9`,
  `0.9-1.0`; process-local and not persisted to SQLite.
- `class_counts` and `prediction_count`: aggregate category counts only.
- No request body, raw ticket text, or raw confidence score is stored.

## Error investigation

1. Check `/summary` for `failed_requests`, `errors_by_type`, and
   `errors_by_endpoint`.
2. Check `/models` for `prediction_errors` and `error_rate` for the active
   concrete version.
3. Use `/errors` for time-bounded aggregates; do not attempt to reconstruct
   individual requests — the system does not retain them.
4. For classifier unavailability, inspect backend startup logs for generic
   error types only; raw input is never logged.
5. If monitoring is degraded, inspect SQLite availability and the bounded
   writer queue; do not delete `monitoring_data`.
