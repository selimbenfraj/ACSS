# Classification MLOps Architecture

## Scope and data boundary

The classification path supports the four configured labels: Incident,
Request, Problem, and Change. Real ACSS data remains unauthorized for this
work. All Phase 3.x end-to-end runs described here use only the generated
`synthetic-v1` corpus. Its metrics are functional examples, not estimates of
ACSS performance or quality gates.

## Module responsibilities

| Module | Responsibility |
| --- | --- |
| `ai_engine/classification/data.py` | Load and validate train/validation/test CSV splits, required columns, labels, and cross-split ID/text overlap. Its default path points to `data/splits/`; synthetic workflows do not call it. |
| `ai_engine/classification/pii/` | Stateless PII detection/redaction, returning span offsets and categories without matched values. Current ruleset is `1.0.0`; missing version state in older artifacts is reported as `unversioned`. |
| `ai_engine/classification/preprocessing.py` | `TfidfSvmConfig`, `ClassificationEstimatorConfig`, and construction of `PIIAnonymizer → TfidfVectorizer → LinearSVC/LogisticRegression`. `build_tfidf_svm_pipeline` remains as the LinearSVC compatibility interface. |
| `ai_engine/classification/train.py` | `train_classification_model` fits either configured estimator on the supplied training partition; `train_classifier` remains the LinearSVC compatibility wrapper. |
| `ai_engine/classification/evaluate.py` | Validate evaluation inputs and return the five contract metrics, classification report, and confusion matrix. |
| `ai_engine/classification/predict.py` | Predict from raw text and save/load the complete PII/vectorizer/classifier pipeline for either supported estimator. |
| `ai_engine/classification/service.py` | Orchestrate training, validation, dataset provenance, code provenance, and optional tracking. Tracking is lazy and can be disabled. |
| `ai_engine/classification/tracking.py` | Classification-specific MLflow adapter. It calls existing `mlops/mlflow/tracking.py` helpers and logs safe metadata, metrics, and aggregate artifacts; it does not log models or use the Registry. |
| `mlops/evaluation/classification_metrics.py` | Shared metric implementation used by classification evaluation. |
| `mlops/mlflow/config.py`, `tracking.py` | Shared tracking configuration, experiment/run management, metadata validation, metrics, and JSON artifact helpers. |
| `scripts/synthetic_classification_baseline.py` | Deterministically generate synthetic multilingual examples and disjoint stratified splits. |
| `scripts/track_synthetic_classification.py` | Compare both estimators on validation, select by the documented rule, evaluate the selected model on test, and verify MLflow records. |

## Reusable interfaces

```python
ClassificationEstimatorConfig(
    estimator="LinearSVC" | "LogisticRegression",
    tfidf=TfidfSvmConfig(...),
    logistic_max_iter=1000,
)

train_classification_model(
    train_texts, train_labels, config: ClassificationEstimatorConfig | None
)

evaluate_classifier(model, texts, labels)
run_classification_service(
    training_data: TextClassificationSplit,
    validation_data: TextClassificationSplit,
    *, config, dataset_provenance, dataset_version, split_seed,
    test_size, tracking=False,
)
save_classifier(model, path)
load_classifier(path)
predict_text(model, text)
```

`ClassificationServiceResult` returns the fitted model/training metadata,
validation metrics, dataset provenance/version, split sizes, code revision and
working-tree state, and an optional MLflow run ID. `tracking=False` is the
default and performs no MLflow calls. With tracking enabled, the service calls
the classification adapter; it does not duplicate experiment, metric, or
artifact helpers.

The existing `TfidfSvmConfig` predates the second estimator and contains shared
linear-classifier values (`C`, class weight, and random state) alongside TF-IDF
values. `ClassificationEstimatorConfig` reuses that object for compatibility.
If more estimator families are added, a separate vectorizer-only and
estimator-only configuration may be justified; no generic plugin framework is
needed for the current two options.

## Training and evaluation lifecycle

1. A caller supplies validated training and validation splits plus provenance.
   The service checks split object types and metadata, then delegates fitting
   to `train_classification_model`.
2. The full sklearn pipeline fits only training texts. PII anonymization runs
   before TF-IDF; inference uses that same pipeline.
3. The service evaluates validation and returns the five contract metrics,
   aggregate classification report, and confusion matrix.
4. For model comparisons, select using validation metrics only. The synthetic
   comparison maximizes macro F1, then accuracy, then prefers LinearSVC.
5. Freeze the selected configuration before evaluating the test split. Test
   metrics are only logged for the selected synthetic candidate.
6. Pipeline persistence uses `save_classifier`/`load_classifier`; this stores
   the complete anonymizer, vectorizer, and estimator. Synthetic round-trip
   tests compare predictions before and after reload.

The service does not automatically evaluate test data, tune hyperparameters,
register a model, or promote aliases.

## Tracking lifecycle and metadata

The optional tracking adapter uses the existing `acss-auto-triage` experiment.
It records estimator and configuration, anonymizer version, dataset provenance
and version, split sizes, split/model random seeds, training duration, and
code revision/state. A dirty working tree is recorded as `git:<revision>+dirty`
with `working-tree-modified`; unavailable Git metadata is explicitly marked
unavailable.

Required tags include component, task, run kind, dataset provenance/version,
model family, and anonymizer version. The base required metric names represent
validation; `validation_` names identify those same values explicitly. A
selected test run also receives `test_` metrics. Allowed artifacts are
aggregate classification reports, confusion matrices, and protocol/config
metadata. Raw or anonymized inputs, ticket examples, text-bearing predictions,
and model artifacts are not logged.

The current local tracking URI resolves to the existing SQLite store at
`.mlflow/mlflow.db`; that does not establish that an HTTP Tracking Server is
running. The adapter does not modify server configuration. Tests use temporary
SQLite stores. The `mlops/mlflow/registry.py` module remains separate and is
not imported or called by the classification adapter.

## Security and limitations

- TF-IDF vocabulary checks use synthetic email, URL, and IP markers only.
- Email, URL, IP, and phone detectors are incomplete; names, organizations,
  and undocumented customer/ticket identifiers are not covered.
- `joblib` loading is intended for trusted artifacts, not untrusted files.
- Synthetic multilingual examples are small, hand-authored, and easy. Scores
  do not measure real language performance or represent ACSS class balance.
- Dataset loading currently uses CSV paths and is not wired directly into the
  service; callers must supply validated `TextClassificationSplit` values.
- Dataset approval, access control, retention/deletion, metric publication,
  language scope, minimum cohort sizes, and real-data acceptance thresholds
  remain governance decisions. Real data access and training remain blocked.

## Future Registry integration

Future registration should consume an already evaluated run through existing
`mlops/mlflow/registry.py` functions. It must require approved thresholds and
an explicit human approval record before candidate/champion alias actions.
Training and the classification service must never promote automatically.
This phase creates no registered model, candidate/champion alias, or registry
workflow.
