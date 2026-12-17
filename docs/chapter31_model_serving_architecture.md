# Chapter 31.1 — Serving Contract and Model Adapter

## Scope

Chapter 31.1 defines the internal classifier contract used by the existing
backend `ClassificationService` and adds a scikit-learn probability adapter.
The backend service remains the API's only orchestration service. The Chapter
30 route and its request/response JSON are unchanged.

No model artifact is loaded, no estimator is fitted, and no network or MLflow
Registry operation is performed by this chapter.

## Shared classifier contract

`Classifier` provides:

- immutable `ClassifierMetadata` describing model identity, family, dataset
  provenance/version, artifact source, anonymizer version where applicable,
  and confidence semantics;
- `predict(text) -> ClassifierOutput`, containing a supported label and an
  estimated probability for that predicted label.

`ClassificationService` validates input, output label, confidence range, and
metadata. Its `ClassificationResult` carries internal model metadata for
runtime policy and diagnostics. The FastAPI response still contains only
`label`, `confidence`, `model_name`, and `model_version`.

## Confidence semantics

`SklearnClassifierAdapter` uses the largest value returned by
`predict_proba` and the corresponding `classes_` entry. The probability vector
must be finite, in `[0, 1]`, and sum to one within a small numeric tolerance.
The adapter never maps `decision_function` scores to confidence.

Metadata separates:

- `confidence_method`, for example
  `predict_proba:max_class_probability` or `development_constant`;
- `confidence_calibrated`, where `True`/`False` is explicit caller metadata
  and `None` means calibration status is unknown.

The adapter does not verify calibration quality. scikit-learn probability
estimates are not automatically calibrated. LinearSVC without `predict_proba`
is rejected; calibration must be fitted and assessed separately without using
the Test partition. Transformer softmax scores also require separate
calibration evaluation before being described as calibrated probabilities.

The development `SyntheticClassifier` is marked `development_only=True`, has
synthetic provenance, and uses `confidence_method=development_constant` with
`confidence_calibrated=False`. Its fixed `0.5` value is fictitious and must not
be interpreted as model confidence or production evidence.

## Boundaries and next phase

This chapter does not resolve or load local/MLflow artifacts, validate artifact
hashes, or initialize model lifecycle state. Chapter 31.2 must add explicit,
fail-closed artifact loading, provenance and version checks, pipeline and
anonymizer validation, and refusal of synthetic provenance in production.
It must not silently fall back to the development classifier.

No real model is approved for serving by this contract. In particular, the
Chapter 29 checkpoint remains unavailable and unvalidated for deployment.

## Chapter 31.2 — Trusted artifact lifecycle

The FastAPI lifespan builds one `ClassificationService` per process. The
`ACSS_CLASSIFIER_MODE` setting must be explicitly set: `development` loads only the
fictitious development dummy; `mlflow` requires `ACSS_MODEL_NAME` and exactly
one of `ACSS_MODEL_VERSION` or `ACSS_MODEL_ALIAS`. An alias is resolved once at
startup and the concrete Registry version is retained in classifier metadata.
Requests do not resolve aliases again. There is no fallback between models or
to the dummy.

The MLflow loader (`mlops/mlflow/serving.py`) accepts only a READY version with
matching version and source-run trust metadata, non-synthetic provenance, the
current PII anonymizer version, the `pii>tfidf>classifier:v1` preprocessing
contract, the canonical four-label contract, and the supported
`predict_proba:max_class_probability` confidence method. The complete pipeline
must contain `PIIAnonymizer`, `TfidfVectorizer`, and a classifier exposing
`predict_proba`; its classes and family must agree with Registry metadata.
MLflow artifacts must use skops and declare exactly the PII anonymizer as a
trusted custom type. Legacy versions without these metadata tags fail closed.

Confidence calibration is recorded separately from its method. Raw
`predict_proba` estimates are marked uncalibrated. A calibrated claim requires
an explicit calibration reference matching the source run. This loader checks
the declaration and its consistency; it does not independently validate the
calibration experiment.

`GET /health/live` reports process liveness. `GET /health/ready` reports 200
only after the configured classifier loaded successfully; otherwise it returns
503 with a generic message. In explicit `mlflow` mode, a loading failure aborts
startup; in an unconfigured/non-serving mode, the process can remain live with
readiness false. Responses and startup logs do not expose exception details.
Shutdown releases the process-local service reference. There is no hot reload.

Configuration example for an explicit MLflow serving selection:

```powershell
$env:ACSS_CLASSIFIER_MODE = "mlflow"
$env:ACSS_MODEL_NAME = "<approved-registered-model>"
$env:ACSS_MODEL_VERSION = "<exact-version>"
# Or unset ACSS_MODEL_VERSION and set ACSS_MODEL_ALIAS to an explicitly approved alias.
```

This configuration does not make a model approved. Synthetic provenance is
always rejected in MLflow serving mode. No Chapter 29 checkpoint is available
or eligible. Production activation still requires an independently approved,
non-synthetic registered model and a configured MLflow backend. This chapter's
tests use mocked Registry clients and temporary metadata only; they do not
validate remote MLflow, PostgreSQL, Docker, or a production artifact.
