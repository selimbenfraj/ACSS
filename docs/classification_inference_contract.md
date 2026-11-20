# Classification Inference Contract

## Scope

This document defines a framework-independent Python contract for future ACSS
backend integration. It does not implement an HTTP API. The current inference
service is independent of FastAPI, Flask, and MLflow at request time: a caller
injects a resolver that returns a loaded model and verified metadata. The
existing MLflow resolver can be used as that adapter.

All implementation tests use synthetic text and, for the Registry integration
test, an isolated temporary SQLite store. No real ACSS data or `data/splits/`
are used. Synthetic provenance is only allowed in tests when explicitly
allowlisted by the test caller.

## Python interface

Module: `ai_engine.classification.inference`

- `ModelSelection(model_name, version=...)` selects one exact registered
  version.
- `ModelSelection(model_name, alias=...)` resolves only that explicitly named
  alias.
- `ClassificationInferenceService(resolver, allowed_provenance=...)` receives
  a backend-specific callable and a required provenance allowlist.
- `predict(selection, text)` returns one `PredictionResponse`.
- `predict_batch(selection, texts)` returns one `BatchPredictionResponse`.

Exactly one of `version` and `alias` must be supplied. The service never picks
an implicit alias and never falls back between aliases or versions. The
resolver must return the selected model's name, version, source run ID,
provenance, anonymizer version, and complete sklearn pipeline. For an explicit
version request, the service verifies the resolver returned that exact model
name and canonical version.

The MLflow adapter is `mlops.mlflow.serving.resolve_classification_model`.
An application can inject a small adapter such as:

```python
def resolve_for_inference(selection):
    return resolve_classification_model(
        selection.model_name,
        version=selection.version,
        alias=selection.alias,
        allow_synthetic=False,
    )
```

The core service does not import that adapter or a web framework.

## Request contract

Single request fields:

```json
{
  "selection": {"model_name": "classifier", "version": "7"},
  "text": "input supplied by the caller"
}
```

For alias selection, `version` is replaced by an explicitly supplied `alias`,
for example `candidate`. Both fields together or neither field is invalid.

Batch request fields:

```json
{
  "selection": {"model_name": "classifier", "alias": "candidate"},
  "texts": ["first input", "second input"]
}
```

Inputs must be strings with at least one non-whitespace character. The
framework-independent core does not trim, normalize, or otherwise alter the
input before passing it through the model pipeline.

No prior repository convention for text or batch limits was found. The service
therefore has configurable initial guards, proposed at **10,000 Unicode
characters per text** and **128 items per batch**. These are provisional
resource-protection defaults, not approved product limits or a production
policy. A backend owner must confirm or replace them before API adoption. The
length check counts Python Unicode code points, not UTF-8 bytes or tokens.

An empty batch is invalid. The entire batch is validated before model
resolution or prediction. If any item is invalid, the request fails as a whole
with its zero-based index; no partial predictions are returned. A batch over
the configured maximum is rejected.

## Response contract

Single response:

```json
{
  "prediction": "Incident",
  "model_name": "classifier",
  "model_version": "7",
  "source_run_id": "<MLflow run ID>",
  "dataset_provenance": "approved",
  "anonymizer_version": "1.0.0"
}
```

Batch response:

```json
{
  "predictions": ["Incident", "Request"],
  "model_name": "classifier",
  "model_version": "7",
  "source_run_id": "<MLflow run ID>",
  "dataset_provenance": "approved",
  "anonymizer_version": "1.0.0"
}
```

Batch predictions preserve input order and use one resolved model identity for
the complete batch. One batch `predict` call is made after validation;
predictions must match corresponding single-item calls for the same fitted
model. Responses expose no vectorizer vocabulary, transformed text, confidence
score, or input echo.

## Error contract

Python exceptions are mapped to future transport responses by the API layer;
this module does not choose HTTP status codes or response envelopes.

| Exception | Meaning |
| --- | --- |
| `InferenceInputError` | Invalid selection, text type/content, batch shape, or configured size limit. |
| `ModelResolutionError` | Requested version/alias is absent, provenance is disallowed or incomplete, or the model cannot be resolved. |
| `ModelLoadingError` | Artifact trust policy, pipeline shape, or anonymizer version is missing or incompatible. |
| `PredictionError` | Prediction failed after successful validation and model resolution. |

Messages identify the failing category or batch index, never echo input text.
Loader and prediction exceptions are replaced with generic messages and the
original exception is suppressed. There is no retry against another version
or alias. The API layer must preserve these distinctions and avoid logging
request or prediction payloads.

## Provenance and compatibility requirements

`allowed_provenance` is mandatory and supplied by the application. Unknown
provenance is rejected. Production configuration must use an explicit
allowlist approved by data governance; tests explicitly allow `synthetic`.
The MLflow adapter independently verifies that model version provenance
matches its source run. Its default behavior rejects synthetic models; tests
must opt into synthetic loading explicitly.

Every resolved model must expose non-empty model name, version, source run ID,
dataset provenance, and anonymizer version. The currently supported
anonymizer version is `1.0.0`; missing or mismatched versions fail closed. The
complete sklearn pipeline must contain the supported `PIIAnonymizer` step.
The MLflow resolver also requires `skops` serialization and exactly the
reviewed PII anonymizer type in the trusted-type list.

## Privacy and security limits

- The inference core and existing helper do not log inputs, anonymized text,
  or prediction payloads. Application middleware, tracing, exception capture,
  and access logs must follow the same rule.
- PII anonymization is incomplete; it does not guarantee that all personal,
  confidential, or identifying content is removed.
- The classifier's output is a label, not a calibrated probability or a
  service-level quality guarantee.
- Model provenance and anonymizer version are necessary checks, not proof of
  business approval. Synthetic models cannot be interpreted as production
  approved models.
- Authentication, authorization, rate limiting, transport security, request
  retention, audit policy, and monitoring belong to the future backend/API
  design and are not implemented here.

## Future API integration

The backend should validate its wire schema, construct `ModelSelection`, pass
the raw text only to `ClassificationInferenceService`, and serialize the
dataclass response. It should map the four error classes to an agreed API error
schema without including text. Model selection should come from trusted
deployment configuration or an authorized request field; the API must not
silently default to `champion`. Before deployment, owners must approve the
provenance allowlist and input/batch limits, test authorization and log
redaction, and validate model behavior on data approved for that purpose.
