# Chapter 47 — Production Inference Hardening

## Scope and outcome

This chapter hardens the existing inference lifecycle and API without changing
model selection, promoting a champion, retraining, downloading a model, or
deploying anything. The active Registry still has no accepted champion (Chapter
45: `ACCEPTED=0`; Chapter 46: no promotion). Production/Registry mode continues
to fail closed, and development dummy inference remains explicitly labelled.

## Inference architecture

- `mlops/mlflow/serving.py::resolve_classification_model` resolves **exactly one**
  requested version or alias, then returns a concrete version. It already
  rejects missing versions, non-`READY` versions, synthetic provenance without
  explicit opt-in, unapproved preprocessing/label/confidence contracts, and
  untrusted skops types. Chapter 47 adds two optional, caller-supplied checks:
  - `expected_artifact_sha256` — verifies `model.skops` with the existing
    `mlops.mlflow.recovery.sha256_file` helper *before* deserialization. When
    `require_promoted_champion=True` and the version carries
    `acss.artifact.sha256`, that tag is used automatically.
  - `expected_dependency_versions` — compares recorded
    `acss.runtime.python` / `.sklearn` / `.skops` tags with caller-supplied
    versions. Missing or mismatched versions fail closed.
  Helpers `verify_artifact_integrity` and `check_dependency_compatibility` are
  standalone and testable without a Registry.
- `backend/app/services/inference_lifecycle.py::ManagedClassificationService`
  owns one immutable `LifecycleSnapshot`. A short lock protects only
  initialization and reload; `classify()` reads a snapshot without a lock, so
  concurrent inference is **not** serialized. `reload()` constructs the next
  generation before swapping it in, rejects silent model name/version changes
  unless `allow_version_change=True`, and keeps the previous generation when
  construction fails. `initialize()` is idempotent.
- `backend/app/main.py` builds the manager during lifespan startup, publishes
  the resolved service once, records load success/failure, and clears the
  manager and service on graceful shutdown.

No dummy fallback exists in `mlflow` mode. `build_classification_service_from_environment`
still requires `require_promoted_champion=True` and raises
`ModelResolutionError` on any resolution failure; the manager preserves that
behavior.

## API behavior changes

`POST /api/v1/ai/classify` keeps its existing request/response contract and adds:

- `MAX_REQUEST_BYTES = 64 * 1024` (derived from `MAX_TEXT_CHARS = 10,000` at up
  to four UTF-8 bytes per character). The `Content-Length` header is checked by
  `enforce_payload_limit` before body parsing; oversized requests receive 413
  with the existing privacy-safe error envelope.
- Control characters other than tab/newline/carriage return (and DEL) are
  rejected with 422. Empty/whitespace-only text and non-string input remain
  rejected. `extra="forbid"` still rejects unsupported fields.
- Prediction output is validated twice: in `SklearnClassifierAdapter`
  (probability shape, finiteness, range, sum-to-one, class labels) and in
  `ClassificationService` (supported label, finite confidence in `[0, 1]`).
  Invalid responses return 502; execution failures return 503.
- Errors remain generic: no stack traces, filesystem paths, Registry URIs,
  credentials, or submitted text are returned.
- Request timeout is intentionally left to the ASGI/server layer; an
  in-process future timeout would abandon work in a thread and is not
  appropriate for this synchronous adapter.

## Security validation

- No raw ticket text is logged by the adapter, service, or endpoint; the only
  log fields are model identity, family, confidence, and error type.
- Monitoring stores only aggregate dimensions (counts, latency, model identity,
  predicted label, allowed error type, and confidence bucket). No request body
  or score is persisted.
- Monitoring authentication is unchanged: `require_monitoring_auth` still
  protects all read-only monitoring endpoints, with a mandatory key in
  staging/production.
- Development dummy output remains labelled `acss-synthetic-dummy` /
  `0.0.0-dummy` with `development_only=True` and constant confidence 0.5.

## Monitoring integration

`MetricsCollector.record_confidence` adds bounded bucket counts
(`0.0-0.5`, `0.5-0.75`, `0.75-0.9`, `0.9-1.0`) exposed as
`confidence_histogram` in the process snapshot and the OpenAPI
`MonitoringSummaryResponse`. Existing request counts, success/failure counts,
latency percentiles, per-model counts, prediction categories, and model-load
failures are unchanged. The histogram is process-local and best-effort, like
the other in-memory counters.

## Performance results

Measured with `scripts/measure_inference_latency.py --samples 500`, using only
the explicitly labelled development dummy and synthetic text. No real customer
data, trained model, Registry, network service, or deployment was involved.
Command: `.venv\Scripts\python.exe scripts/measure_inference_latency.py --samples 500`.

| Measurement | Value |
|---|---:|
| Cold construction (dummy, not a real artifact load) | 0.011 ms |
| Warm median inference | 0.004 ms |
| Warm P95 inference | 0.004 ms |
| Throughput (500 in-process calls) | 262,756.9 inferences/s |

These numbers are reproducible in-process measurements of a constant dummy,
not a production capacity claim. Real model load time includes artifact
download, hash verification, trusted deserialization, and contract checks, and
was not measured here because no accepted champion exists.

## Tests executed and exact results

| Command | Result |
|---|---|
| `.venv\Scripts\python.exe -m pytest -q tests/unit/test_inference_hardening.py` | 11 passed |
| `.venv\Scripts\python.exe -m pytest -q tests/integration/test_inference_hardening_api.py` | 5 passed |
| `.venv\Scripts\python.exe -m pytest -q tests/unit/test_ai_api.py tests/unit/test_inference_hardening.py tests/integration/test_inference_hardening_api.py` | 35 passed |
| `.venv\Scripts\python.exe -m pytest -q tests/unit tests/integration` | 541 passed, 14 pre-existing MLflow deprecation warnings |
| `ruff check backend ai_engine mlops scripts tests` | All checks passed (Ruff 0.9.4; CI pins 0.14.10) |
| `.venv\Scripts\python.exe -m compileall -q backend mlops scripts/measure_inference_latency.py tests/unit/test_inference_hardening.py tests/integration/test_inference_hardening_api.py` | exit 0 |

Coverage includes valid inference, invalid/empty/control-character input,
oversized payloads, invalid prediction responses, missing champion/failed
initialization, artifact hash verification, dependency compatibility, reload
with and without version change, concurrent initialization and inference,
development dummy mode, production fail-closed behavior, monitoring
aggregation, and absence of raw text in logs and monitoring snapshots.

## Limitations

- No production champion exists, so real artifact load time, real inference
  latency, and Registry failure behavior under a promoted model were not
  measured end-to-end.
- The lifecycle manager prevents silent version switches within one process but
  cannot stop an external actor from changing a Registry alias between loads.
- Confidence buckets are process-local and are not persisted to SQLite.
- Payload size is enforced from `Content-Length`; chunked requests without that
  header remain bounded only by the 10,000-character schema limit.
- No distributed rate limiting, circuit breaker, or server-level timeout was
  introduced; these remain deployment concerns.

## Files created and modified

Created: `backend/app/services/inference_lifecycle.py`,
`scripts/measure_inference_latency.py`,
`tests/unit/test_inference_hardening.py`,
`tests/integration/test_inference_hardening_api.py`,
`docs/mlops/chapter47_production_inference_hardening.md` (this file).

Modified: `mlops/mlflow/serving.py` (artifact/dependency checks),
`backend/app/api/v1/ai.py` (payload limit, confidence bucket),
`backend/app/services/classification_service.py` (control characters),
`backend/app/monitoring/metrics.py` and `runtime.py` (confidence histogram),
`backend/app/schemas/monitoring.py` (schema field), and `backend/app/main.py`
(lifecycle manager wiring). All prior content was preserved. The 25 staged CSV
deletions remain staged; branch `Aziz`, HEAD `6ee9467`; no commit, push, reset,
clean, database reset, volume deletion, training, promotion, or deployment.
