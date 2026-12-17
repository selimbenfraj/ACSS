# Chapter 36 — Production Model Serving

## 1. Scope and current status

This chapter connects the existing Chapter 30 FastAPI endpoint to the trusted
MLflow loader and the Chapter 35 promotion record. It adds a production serving
path; it does not train, download, or activate a model. There is currently no
known non-synthetic champion approved in the local Registry, so the production
path has not been exercised against a real registered model. A passing test
with a synthetic test double is not evidence of production deployment.

## 2. Architecture

```mermaid
flowchart LR
    R[MLflow Registry exact model version] --> V[Chapter 35 champion and approval verification]
    V --> T[Chapter 31 Trusted Model Loader]
    T --> A[skops format, trust list, metadata and pipeline checks]
    A --> S[One process-local ClassificationService]
    S --> F[FastAPI POST /api/v1/ai/classify]
    F --> C[Existing HTTP response contract]
    H[GET /health and /health/live] --> P[Process liveness]
    Q[GET /ready and /health/ready] --> S
```

`backend/app/main.py` owns one FastAPI lifespan. At startup,
`build_classification_service_from_environment` constructs one service and
stores it on application state. Route requests reuse that instance; there is
no per-request Registry lookup, model reload, hot reload, or fallback.
`backend/app/services/classification_service.py::ClassificationService`
remains the sole classification orchestrator and the Chapter 30 HTTP response
schema is unchanged.

## 3. Promotion verification

`mlops.mlflow.promotion.verify_promoted_champion_for_serving` checks that the
requested exact version is `READY`, is the current `champion` alias target, and
has a Chapter 35 completed promotion event bound to its model name, version,
evaluation fingerprint, and stored approval record. The approval record must
say `APPROVED`, bind the same evaluation and version, and include an approver,
reason, and timezone-aware timestamp. Synthetic provenance is rejected.

The completed Chapter 35 transition stores aggregate acceptance evidence and
the dataset, code, and protocol fingerprints. Serving recomputes the Chapter 34
decision and fingerprint, then checks the retained evaluation run's status,
required protocol/provenance tags, and test metrics against that evidence
before accepting the promotion history.

In production mode, an explicitly supplied version must still be the active
champion. If an alias is configured, it must be exactly `champion`; `candidate`
and arbitrary aliases are not accepted. No latest-version selection or alias
fallback occurs. This verifies the persisted Chapter 35 trace; MLflow tags are
mutable and do not cryptographically authenticate the approver. External
governance must still authenticate approval.

## 4. Trusted Model Loader

The serving path calls `mlops.mlflow.serving.resolve_classification_model`
with `allow_synthetic=False` and `require_promoted_champion=True`. It resolves
the configured model name and exact version/alias once, then checks Registry
readiness, source-run metadata, task and dataset provenance, anonymizer and
label contracts, confidence semantics, and supported preprocessing structure.
The loaded artifact must use MLflow's `skops` format and exactly the existing
allowlisted type policy for its supported pipeline. The complete fitted
pipeline is loaded; serving does not recreate TF-IDF or PII preprocessing.

The existing loader does not provide an independent cryptographic artifact
checksum or immutable signature. Its integrity boundary consists of exact
Registry resolution, MLflow artifact retrieval, skops serialization/trusted
type checks, the registered logged-model ID/source match, and structural plus
provenance validation. Artifact signing and tamper-proof approval storage are
not implemented.

## 5. Classification Service and HTTP contract

`POST /api/v1/ai/classify` keeps the existing request and response:

```json
{"text": "A ticket description"}
```

```json
{
  "label": "Incident",
  "confidence": 0.87,
  "model_name": "approved-classifier",
  "model_version": "3"
}
```

The example values are illustrative. The response schema exposes the label,
the adapter's largest `predict_proba` value, and concrete model identity. It
does not expose raw transformed text, vectorizer vocabulary, source paths, or
Registry credentials. `confidence_calibrated` remains internal provenance;
the numeric field alone does not imply empirical calibration quality.

## 6. Configuration and modes

The mode must be explicit:

```powershell
# Local API wiring only; returns the fictitious development dummy.
$env:ACSS_CLASSIFIER_MODE = "development"

# Trusted Registry serving; configure exactly one selection.
$env:ACSS_CLASSIFIER_MODE = "mlflow"
$env:MLFLOW_TRACKING_URI = "<configured-local-or-approved-tracking-uri>"
$env:ACSS_MODEL_NAME = "<registered-model-name>"
$env:ACSS_MODEL_VERSION = "<exact-version>"
# Or remove ACSS_MODEL_VERSION and set ACSS_MODEL_ALIAS = "champion".
```

`MlflowConfig.from_env()` remains the source of the tracking URI. Its existing
local SQLite default remains in effect when no URI is set. The selected
version must pass Chapter 35 verification; setting these environment variables
does not approve a model. In `mlflow` mode, missing configuration or any
resolution, promotion, metadata, or artifact failure aborts application
startup with a generic error. No dummy fallback occurs. Do not put credentials
in source files or command history; use the deployment's secret mechanism.

In `development` mode only, `SyntheticClassifier` is available as a clearly
identified wiring placeholder. It always returns a fictitious label and
confidence of `0.5`; it is neither trained nor a valid evaluation or serving
candidate.

## 7. Lifecycle and health

Startup → exact Registry resolution → Chapter 35 verification → trusted load
and contract validation → one in-process service → request reuse → service
reference release at shutdown. A failure in explicit `mlflow` mode prevents
startup. In non-serving/unconfigured mode, the process can remain live while
readiness stays false.

The resolved version is pinned for the life of the process. Promotion or
rollback does not hot-reload existing workers; restart/redeploy serving
processes after an approved alias change to load the newly selected version.

- `GET /health` and the existing `GET /health/live` report process liveness.
- `GET /ready` and the existing `GET /health/ready` return `200` only when a
  classifier is loaded; otherwise they return a generic `503`.
- Classification before readiness returns a generic `503`.

Health responses contain no model paths, credentials, or exception details.

## 8. Observability and privacy

Standard structured Python logs record startup identity/version, successful
classification model identity, and generic error categories. They never record
request text or exception messages from model execution. No dedicated counter
or latency metrics backend exists in the current repository, so prediction
counts, latency histograms, and error metrics are deferred; this chapter does
not add a second monitoring stack.

## 9. Tests

Chapter 36 tests use in-memory Registry clients, temporary artifact metadata,
synthetic fitted pipelines or controlled classifier doubles. They exercise
promotion-record verification, fail-closed configuration, startup failure,
service reuse, readiness, prediction responses, and log privacy. Existing
Chapter 30, 31, 34, and 35 tests remain regression coverage. They do not use
real ticket data, a remote MLflow/DagsHub service, or a production approval.

## 10. Limitations and activation requirements

- No Chapter 29 XLM-R checkpoint is available or eligible.
- No non-synthetic model has been loaded or served in this chapter.
- No production champion or real approval is created by the tests.
- The local Registry must contain a Chapter 35 completed promotion trace and
  active champion for a model that passes the trusted loader.
- Approval identity is recorded but not authenticated by this application.
- Registry tags and aliases are mutable; a completed record is not a signed
  attestation.
- Artifact checksums/signatures, authentication/authorization for the API,
  operational metrics, capacity testing, and deployment validation are not
  implemented here.

Before activation, an authorized non-synthetic model must complete the
approved evaluation and approval process, be explicitly promoted through the
Chapter 35 API, and pass a local controlled serving validation. This chapter
does not perform that promotion or activation.
