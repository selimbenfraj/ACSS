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
metadata. The adapter does not log a model by default; the unified synthetic
workflow below explicitly logs only the selected fitted pipeline. Raw or
anonymized inputs, ticket examples, and text-bearing predictions are never
logged.

The current local tracking URI resolves to the existing SQLite store at
`.mlflow/mlflow.db`; that does not establish that an HTTP Tracking Server is
running. The adapter does not modify server configuration. Tests use temporary
SQLite stores. The `mlops/mlflow/registry.py` module remains separate and is
not imported or called by the classification adapter.

## Unified synthetic experiment and Registry workflow

`scripts/track_synthetic_classification.py:track_synthetic_comparison()` is the
single orchestration entry point for the current synthetic comparison. It
generates the existing fixed splits, trains both estimator configurations with
the existing service, selects by validation macro F1, then accuracy, then
LinearSVC preference, and evaluates test only for the selected model. These
selection and split rules are unchanged.

Both candidate runs retain their validation metrics and selection protocol.
The selected run alone receives test metrics/reports and the complete sklearn
pipeline as a logged model. Its run ID is added to each run's selection tag and
protocol metadata. No raw text or dataset is logged. Registry operations are
opt-in through `track_synthetic_comparison(register_candidate=True)` or the
CLI flag `--register-candidate`; a previously selected run can be retried with
`--register-run-id RUN_ID` without repeating training or tracking. That path
revalidates finished status, selection tags, synthetic provenance, estimator,
anonymizer version, dataset fingerprint, and the contract metrics before using
the Registry's idempotent registration helper. Local SQLite remains the default
when no remote tracking URI is configured. The legacy
`scripts/register_synthetic_classification_candidate.py` entry point now
delegates to this workflow instead of fitting a second LinearSVC.

Registration passes the selected run ID to `register_run_model()`, which
resolves the already logged MLflow 3 model, checks the run's validation metric
and metadata, then creates a version. `promote_model(..., alias="candidate")`
assigns the candidate alias; this flow never requests `champion`. The workflow
then checks the registered version, source run, synthetic provenance, dataset
fingerprint, estimator family, readiness, and candidate alias target.

The workflow reports `training`, `test_evaluation`, `tracking`,
`tracking_verification`, `registration`, `candidate_alias`, or
`registry_verification` as the failing stage. The error carries only the
exception type and safe partial state (such as run IDs or a registered version),
not exception text or input text. MLflow operations are not transactional: a
tracking error can leave completed candidate runs; registration can leave a
version before alias assignment; alias assignment can succeed before later
registry verification fails. Such cases raise an error and are not reported as
a completed workflow. Registry registration retries for the same run continue
to use the existing idempotency checks. Rerunning the full experiment creates
new training runs and is not an idempotent replacement for retrying only the
Registry stage. The CLI exits non-zero and emits a safe JSON failure record to
stderr with the failed stage, exception type, and available partial state.

### Code fingerprint and reproducibility boundary

`ai_engine/classification/provenance.py:collect_code_provenance()` supplements
the Git revision and broad working-tree state with a deterministic SHA-256
fingerprint. The fingerprint covers the current working-tree bytes (including
staged and unstaged edits) of the classification package, shared MLflow
helpers, classification metrics, relevant classification scripts, root
project configuration, and requirements files. Non-ignored untracked files in
that scope are included. MLflow records the digest, scope identifier,
completeness flag, status, and count of included untracked source files. The
existing dataset fingerprint remains a separate value and is not replaced.

The fingerprint is a reproducibility identifier, not a privacy mechanism: it
does not store source bytes, paths, diffs, or secret values, but a digest can
still reveal equality between matching inputs. `.env*`, ignored files,
notebooks, tests, documentation, datasets, environments, caches, and model or
build artifacts are outside its declared scope. A scoped file that cannot be
read or exceeds the per-file limit makes the fingerprint unavailable and
incomplete; tracking and training continue with that status rather than
claiming a complete fingerprint. If Git itself is unavailable, revision,
working-tree state, and fingerprint are explicitly unavailable. This scoped
hash therefore does not identify every input that could affect execution,
such as untracked notebooks, local environment variables, or dependency
artifacts beyond the captured requirements/configuration files. Runtime
package metadata is recorded separately where available.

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
