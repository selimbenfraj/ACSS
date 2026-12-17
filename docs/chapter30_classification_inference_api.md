# Chapter 30 — Classification Inference API

## Architecture

`POST /api/v1/ai/classify` is a thin FastAPI adapter over the framework-independent
`ClassificationService` in `backend/app/services/classification_service.py`. The
route obtains the service through `get_classification_service`; callers and tests
can replace that dependency using FastAPI dependency overrides.

## Request and response

Request:

```json
{"text": "A synthetic example"}
```

Successful response:

```json
{
  "label": "Incident",
  "confidence": 0.5,
  "model_name": "acss-synthetic-dummy",
  "model_version": "0.0.0-dummy"
}
```

The text must be a non-empty string, at most 10,000 characters. The current size
limit is provisional and follows the existing inference contract's guard; it is
not a production policy. Labels are restricted to `Incident`, `Request`,
`Problem`, and `Change`; confidence must be finite and within `[0, 1]`.

## Current classifier status

The default injected `SyntheticClassifier` always returns a fixed placeholder
label and confidence. It does not inspect the input and is present only to prove
the API wiring. The confidence is not calibrated and is not a meaningful model
score. No real ACSS classification model has been validated for serving. Chapter
29 validation results are not a deployable model, and this endpoint does not load
XLM-R, MLflow, or a registry model.

## Errors and privacy

Invalid request text is returned as HTTP 422. Classifier execution failures are
returned as a generic HTTP 503, and invalid classifier output as HTTP 502. The
route does not include classifier exception details or request text in responses.
The endpoint does not log inputs. Production use still requires a validated model,
an approved confidence definition, operational monitoring, authentication, and
deployment policy.
