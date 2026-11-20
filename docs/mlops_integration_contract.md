# ACSS MLflow Integration Contract

## 1. Purpose and implementation status

This document defines the shared integration contract for ACSS classification,
retrieval-augmented generation (RAG), and anomaly-detection pipelines. It reuses
the MLflow configuration, tracking helpers, evaluation functions, and registry
already present in `mlops/`.

The contract below distinguishes the current implementation from the behavior
required of future pipeline integrations. In particular, the repository does
not yet contain working ACSS training, RAG, anomaly-detection, or serving
pipelines. The current XLM-R adapter logs a model that its caller has already
trained and evaluated. Common tags and run-kind values described here are
contract requirements; the current tracking helpers do not automatically
populate or validate all of them.

## 2. Existing interfaces to reuse

### Configuration and tracking

`mlops/mlflow/config.py` provides `MlflowConfig.from_env()`, `get_config()`,
`MlflowConfig.experiment_name(component)`, and local artifact-path configuration.
The default experiment names are:

| Component key | Experiment name |
| --- | --- |
| `auto_triage` | `acss-auto-triage` |
| `rag` | `acss-rag-drafting` |
| `anomaly` | `acss-anomaly-detection` |

`mlops/mlflow/tracking.py` provides `configure_tracking`, `ensure_experiment`,
`start_experiment_run`, `log_parameters`, `log_metrics`, `log_json_artifact`,
`log_artifact`, `log_sklearn_model`, and `log_transformers_model`.
`log_metrics` rejects booleans, non-numeric values, and non-finite values.
Metadata validation rejects likely sensitive keys, long strings, and email
addresses. Artifact helpers reject unsafe JSON artifact paths and missing file
artifacts. These checks reduce risk but do not replace pipeline-level privacy
review.

`mlops/pipelines/training_pipeline.py` provides
`log_training_evaluation(metrics, *, json_artifacts=None, file_artifacts=None)`.
It requires an active MLflow run, logs the supplied metrics and artifacts, and
raises if no run is active. It does not calculate metrics or create a run.

### Evaluation, registry, and monitoring

The implemented evaluation functions are:

- `mlops/evaluation/classification_metrics.py::evaluate_classification(y_true, y_pred)`
- `mlops/evaluation/rag_metrics.py::evaluate_retrieval(relevant_by_query, retrieved_by_query, *, k, citation_correctness=None, groundedness_scores=None, generation_latencies_seconds=None)`
- `mlops/evaluation/anomaly_metrics.py::evaluate_anomalies(y_true, y_pred, *, detection_latencies_seconds=None)`

They compute from caller-supplied observations. RAG relevance and anomaly
classification metrics require labels; optional quality and latency measures
require explicit observations. Missing observations are not represented as
zero-valued metrics.

`mlops/mlflow/registry.py` provides `validate_metrics`, `register_run_model`,
`promote_model`, and `rollback_champion`. Registration checks thresholds against
metrics on the source run and requires a ready logged model. Promotion
revalidates the metric snapshot stored on the model version and assigns an
alias. The only accepted aliases are `candidate` and `champion`; lifecycle
states are tags. Rollback requires a validated, older version and a non-empty
reason. These functions do not implement an identity-aware human approval
system or enforce serving authorization.

`mlops/monitoring/thresholds.py` provides `MonitoringThresholds` and
`investigations_required`. `mlops/monitoring/data_drift.py` provides
`create_data_drift_report(reference_data, current_data, output_path)` when the
optional Evidently dependency is installed. Neither function schedules
monitoring or retraining. `mlops/monitoring/latency.py` and
`mlops/monitoring/model_performance.py` are currently empty.

### XLM-R adapter

`mlops/pipelines/xlmr_mlflow_adapter.py` provides
`XLMRTrainingMetadata`, `XLMRLoggingResult`, and
`log_xlmr_training_result(trained_model, metadata, *, evaluation_metrics,
classification_report, confusion_matrix, training_duration_seconds,
registered_model_name=None, registration_minimums=None)`. It validates the
required classification metrics and metadata, opens an `auto_triage` run,
logs the supplied model, metrics and aggregate artifacts, then optionally
registers the logged model when both the model name and threshold mapping are
provided. It does not load a dataset, train, tokenize, or calculate evaluation
results. It currently does not accept or populate all common tags specified in
this contract; adding that support requires a separately reviewed code change.

## 3. Common run contract

All pipeline integrations must use the existing `MlflowConfig` and tracking
helpers. Each run must identify its component and task, retain reproducibility
metadata, and contain only measurements and artifacts produced by that run.

### Experiments and tags

Use the three existing experiment names listed above. Every pipeline run must
include these tags:

| Tag | Meaning |
| --- | --- |
| `acss.component` | `classification`, `rag`, or `anomaly_detection` |
| `acss.task` | Specific task, such as ticket-type classification or document retrieval |
| `acss.dataset.version` | Immutable dataset, corpus, or evaluation-set identifier/version |
| `acss.code.version` | Git commit or other immutable source revision |
| `acss.model.family` | Algorithm or model family, such as `linear_svm`, `xlm-roberta`, or a detector name |
| `acss.run.kind` | Exactly `training`, `evaluation`, or `inference` |

These are required by this contract but are not currently automatically applied
by `start_experiment_run` or checked by the generic tracking helpers.

### Parameters and reproducibility

Log the effective configuration, not just requested defaults. Depending on the
pipeline, parameters must identify:

- Dataset/corpus and split versions, split names and split-generation method.
- Model or algorithm identifier and version, tokenizer and embedding/LLM
  identifiers where applicable.
- Hyperparameters, feature/schema version, preprocessing and chunking settings,
  retrieval settings, and detection threshold.
- Seed, deterministic settings, software/runtime versions, and relevant
  hardware/precision settings when they affect results.

Use MLflow parameters for run configuration and tags for searchable identity
and lifecycle context. Structured configuration may be logged as JSON
artifacts as well. Do not log secrets, personal identifiers, raw examples, or
free text as parameters or tags.

### Metrics

Only log finite numeric metrics calculated from actual observations. Required
metrics for a pipeline evaluation must be checked before registry registration
or promotion. A missing metric is a validation failure; never fill it with
zero. Metrics unavailable because labels or judgments do not exist must be
omitted and described as unavailable in the evaluation report.

The generic `log_metrics` helper validates type and finiteness, but it does not
know which metrics are required for each task. Pipeline-specific validation
must enforce those requirements before invoking registry operations.

### Artifacts and data protection

Permitted artifacts include:

- Trained models and required tokenizers or preprocessing components.
- Label mappings and versioned feature/configuration snapshots.
- Aggregate evaluation reports, confusion matrices, and summary results.
- RAG corpus/index version manifests and aggregate retrieval/generation
  evaluation results.
- Anomaly thresholds and aggregate score/evaluation reports.

Never log raw tickets, personal data, confidential prompts, raw documents, or
unredacted query/response examples. Do not package a raw corpus or customer
dataset as a model artifact. Store large model/index artifacts only where
approved by the project data-retention policy; log immutable references and
checksums where storing the source material is inappropriate.

## 4. Pipeline-specific contracts

### Classification

Each classification evaluation run must identify the dataset version, target,
train/validation/test split provenance, preprocessing version, label mapping,
model family, and effective hyperparameters. The label mapping used by the
model must be persisted with the model so that serving decodes predictions
consistently.

The validation result must include finite, actually calculated:

- `accuracy`
- `precision_macro`
- `recall_macro`
- `f1_macro`
- `f1_weighted`

The existing `XLMRTrainingMetadata` and adapter require these five names. The
existing `evaluate_classification` function returns these values together
with a classification report, confusion matrix, and labels. Pipeline code
must pass evaluation results from the intended validation split; final test
results must not be used to tune or select a model.

Log the complete model or pipeline and tokenizer where applicable, label
mapping, classification report, confusion matrix, training/evaluation
configuration, and aggregate results. For TF-IDF and classical estimators,
log a loadable scikit-learn pipeline containing preprocessing and estimator.
For XLM-R, log the model and tokenizer in the Transformers-compatible form
required by the existing helper. Registration must specify approved thresholds
for the metrics recorded on that run.

### RAG

Each RAG run must identify the corpus/document version and index version or
content fingerprint, embedding model and version, LLM and version, chunking
configuration, retrieval configuration (including `k` and filters), and the
judged evaluation-query set version. Do not use document text or confidential
prompts as MLflow metadata.

For judged retrieval data, `evaluate_retrieval` provides Recall@K, MRR, and
NDCG@K. Citation correctness, groundedness, and generation latency are
optional outputs only when explicit boolean/score/latency observations are
provided. Generation quality must not be inferred from the fact that a response
was produced. The current evaluation function does not calculate general LLM
quality or automatically judge citations/groundedness.

Log aggregate evaluation results and safe manifests/configurations. Log a
deployable RAG model or pipeline only after a model packaging interface is
implemented; the repository currently has no RAG MLflow adapter or RAG model
serving artifact contract.

### Anomaly Detection

Each anomaly run must identify dataset and feature-schema versions, algorithm,
effective hyperparameters, time/windowing configuration, and the effective
detection threshold. The threshold used for evaluation must be the same one
that is recorded and later used by serving.

When ground-truth labels exist, `evaluate_anomalies` calculates binary
precision, recall, and F1; false-positive rate is included only when negative
examples exist. Detection latency is included only when measured. Without
ground-truth labels, log descriptive score/volume statistics as clearly named
descriptive metrics or artifacts; do not report precision, recall, F1, or
accuracy as if they were measured.

Log the detector/threshold configuration, loadable model where applicable,
and aggregate score and evaluation reports. There is currently no anomaly
training adapter or model-serving integration.

## 5. Model lifecycle and failure boundaries

The intended lifecycle is:

**Training → Evaluation → MLflow Tracking → Quality Gates → Model Registry →
Candidate → Explicit Human Approval → Champion → Serving**

1. Training creates a run and records its effective configuration. It must
   never assign or change the `champion` alias.
2. Evaluation calculates required metrics from the designated validation
   data and logs aggregate reports. Missing required metrics fail validation;
   they are never replaced with zero.
3. Quality gates compare the source run’s recorded metrics with explicitly
   approved thresholds.
4. Registration creates an immutable model version only for a ready logged
   model whose source run passes the specified thresholds. Registration does
   not promote an alias.
5. `candidate` and `champion` are mutable aliases pointing to registered model
   versions; they are not separate model versions. Candidate promotion is an
   explicit registry operation.
6. A human approval must be recorded before champion promotion. The existing
   code does not implement approver identity, authorization, or approval
   records. Until that mechanism is added, champion promotion must be performed
   only through the separately controlled approval procedure and must retain
   an auditable reference to that approval.
7. Serving must resolve the approved champion version and report the model
   name/version used for each operational decision. This serving behavior is
   not implemented yet.
8. Rollback uses `rollback_champion` to point the champion alias to an older,
   ready version with a validation record, and requires a non-empty reason.

Training/evaluation failures and registry failures must be reported separately.
If training or artifact logging raises within the active run, do not catch and
convert the exception into success; preserve the failure and its run ID when
available. If training completed but registration or promotion failed, report
that the run/model artifact exists while the registry transition failed. Never
claim that a model is candidate, champion, or serving unless the relevant
operation succeeded and was verified.

## 6. Error handling requirements

- **Tracking configuration failure:** stop before training or logging if the
  configured backend cannot be reached. Preserve the configuration error and
  do not silently switch to a different tracking store.
- **Invalid metrics:** reject non-numeric, boolean, NaN, or infinite values;
  reject missing task-required metrics at the pipeline quality-gate boundary.
- **Failed training:** propagate the original error, mark/report the run as
  failed, and do not register a partial model.
- **Failed artifact logging:** propagate the error and do not report a complete
  evaluation or successful run artifact set.
- **Failed model registration:** report the completed run and the failed
  registration separately. Do not claim a registered model version exists.
- **Failed alias promotion:** report the existing alias state and failed
  transition; do not claim the new model is candidate/champion. Verify the
  alias after a successful call.
- **Model loading failure:** fail the serving request safely, emit an
  operational error without ticket/prompt/document contents, and do not
  silently load an unapproved fallback model.

Do not swallow exceptions. Any exception translation must retain the cause and
must not make a failed operation appear successful.

## 7. Testing expectations

### Unit tests (no external service or large model download)

- **Classification:** preprocessing, label mapping, split/provenance validation,
  metric calculations, deterministic settings, serialization, prediction, and
  missing/invalid metric rejection using small fixtures or fakes.
- **RAG:** document/chunk metadata handling without raw-content logging,
  retrieval ranking and metrics on synthetic judged data, and generation
  evaluation with mocked model calls.
- **Anomaly:** feature preparation, threshold behavior, metrics with labels,
  descriptive-only outputs without labels, and model serialization on fixtures.
- **MLflow adapters:** required metadata/metrics, common tags, model/tokenizer
  logging call, safe artifacts, run association, and propagated failures.
- **Quality gates:** required metric presence, finite values, threshold
  boundaries, and proof that missing metrics are not defaulted to zero.
- **Registry/rollback:** source-run association, registration rejection,
  candidate/champion alias behavior, approval hook/policy, and rollback to an
  older validated version. Use a temporary backend where supported.
- **Serving:** champion resolution, returned model version, prediction schema,
  and safe behavior when a model cannot be loaded.

Existing relevant unit tests are in `tests/unit/test_mlflow_tracking.py`,
`test_mlops_metrics.py`, `test_xlmr_mlflow_adapter.py`, and
`test_compose_config.py`. Current tests exercise tracking, metric helpers,
registry operations, and the XLM-R adapter with a mocked Transformers model;
they do not constitute full ACSS training, RAG, anomaly, or serving tests.

### Integration tests (external processes/services or deployment required)

- **MLflow backend integration:** connect to the configured Tracking Server,
  create a run, retrieve metrics/artifacts/model, and verify run status.
- **Docker end-to-end:** start the existing MLflow/PostgreSQL Compose services,
  verify health and database connectivity, log and retrieve an experiment,
  restart without deleting volumes, then verify metadata and artifacts persist.
- **Full pipeline integration:** run small, deterministic classification/RAG/
  anomaly fixtures through their actual pipeline and MLflow adapter.
- **Serving integration:** load a registered approved version through the API
  and exercise prediction and error paths.

These integration tests must be separated from Docker-free unit tests and run
only in an environment with the required services available. Do not describe
static Compose validation or mocked adapter tests as Docker deployment
validation.

## 8. Decisions still requiring agreement

Before implementing the pipelines, developers must agree on:

1. Dataset/corpus locations, access controls, immutable versioning, and split
   provenance; this document does not select a data source.
2. The approved classification labels and label mapping, metric thresholds,
   and which split is authoritative for registry gates.
3. RAG evaluation-query/judgment ownership, corpus/index version identifiers,
   approved embedding/LLM identifiers, and generation-quality criteria.
4. Anomaly ground-truth availability, feature/window definitions, threshold
   selection process, and which descriptive metrics are operationally useful.
5. Human approver identity, authorization, approval record format, and the
   mechanism that must be checked before assigning `champion`.
6. Serving interface, champion refresh policy, rollback authority, and
   operational fallback policy.
7. Model/index artifact retention, storage limits, and data-governance rules.
8. Whether common tags should be added to the current helper API or populated
   and validated by each adapter, without duplicating tracking behavior.

No new MLflow infrastructure or tracking abstraction is introduced by this
contract. Future implementation should extend or call the existing interfaces
only where a concrete pipeline requirement is not already covered.
