# Classification Model Lifecycle Readiness

## Scope and safety boundary

This lifecycle work uses only `synthetic-v1`. No ACSS ticket CSV or
`data/splits/` path is read. The synthetic classifier is not a business-quality
candidate: its scores cannot approve real-world serving or substitute for
approved real-data evaluation. No champion alias is assigned in this phase.

## Lifecycle

```mermaid
flowchart LR
    A[Train on approved split] --> B[Evaluate validation]
    B --> C[MLflow Tracking]
    C --> D[Quality review with approved real-data evidence]
    D --> E[Register model version]
    E --> F[Explicit candidate alias]
    F --> G{Human approval reference and non-synthetic provenance?}
    G -->|Yes, explicit call| H[Champion alias]
    G -->|No or synthetic| I[Remain candidate]
    H --> J[Serving]
    H --> K[Rollback to older ready version]
    K --> J
```

The synthetic tracking script registers the selected run without assigning an
alias. It has no training hook, service call, or tracking adapter that
automatically registers or promotes a model. A historical synthetic Registry
version may retain its previously assigned candidate alias; Chapter 35 does
not rewrite that Registry history.

## Audited Registry behavior

### Registration

`mlops/mlflow/registry.py::register_run_model` requires a run ID, model name,
and non-empty metric minimums. It reads metrics from the source run, rejects
missing/invalid/below-threshold values, requires exactly one matching logged
model in `READY` status, then registers its MLflow 3 model-ID URI. Registration
does not assign an alias. The returned version is tagged `Staging` and stores
the validation metric snapshot.

The helper now carries source-run provenance tags onto the model version and
adds `acss.source_run_id`. Caller tags cannot silently replace conflicting
source-run provenance. A missing logged model fails before registration.

### Candidate and champion aliases

The legacy `promote_model` entry point now fails closed. Alias changes must use
`mlops.mlflow.promotion.promote_approved_version`, which binds an explicit
human decision to one exact model version, final evaluation run, dataset/code/
protocol fingerprints, target alias, and previous alias version. The API
rechecks the Chapter 34 gate and Registry/run metadata before changing either
allowed alias. Synthetic provenance is barred from `champion`.

Champion assignment through the controlled API requires all of the following:

- Source-run and registered-version provenance are present and match.
- Provenance is not `synthetic`.
- A non-empty `approval_record` is supplied and attached as
  `acss.approval.record`.
- Stored metrics pass caller-supplied minimums.

The helper records an approval reference but cannot authenticate the approver,
verify the approval system, or establish that the reference represents valid
business authorization. That remains an external governance control. No real
approval reference has been supplied or created here.

### Rollback and error behavior

`rollback_champion` requires a ready target with stored validation metrics, an
existing champion, a non-empty reason, and a target version older than the
current champion. It changes the champion alias and records
`acss.rollback_reason`; it does not delete versions or erase history. Alias
mutation and subsequent lifecycle/reason tags are separate backend operations,
not an atomic transaction. A failure during later tag updates can leave the
alias changed while some metadata is stale; this should be addressed before
production use.

Registry operations surface MLflow and validation exceptions rather than
reporting success after a failed request. Chapter 35 records append-only
decision and transition history tags, but MLflow does not make alias and tag
operations transactional. A failed transition can therefore leave partial or
unknown state; inspect the exact version's history and current alias before a
retry. Registration can still leave a
partially tagged registered version if a backend error occurs after MLflow
creates the version; automated compensation is not implemented.

## Local backend verification

The configured tracking backend is the existing SQLite store at
`.mlflow/mlflow.db`; the configuration was not changed. Registry API behavior
was tested against isolated SQLite stores and then against the configured
local store. Synthetic model logging, registration, metadata propagation,
candidate alias assignment, registry-model loading, and prediction equivalence
all succeeded on SQLite. This demonstrates the local file-backed Registry
path; it does not establish an HTTP Tracking Server or production database
availability.

## Model artifact strategy

The logged artifact is the complete scikit-learn pipeline:

`PIIAnonymizer → TfidfVectorizer → LinearSVC` (or LogisticRegression).

MLflow's current sklearn flavor defaults to `skops`, which rejects the custom
`PIIAnonymizer` unless the type is explicitly trusted. The classification
adapter therefore logs with `skops` and trusts only the fully qualified
`PIIAnonymizer` class. No input example or model signature is supplied. The
pipeline is loaded from the registered version and compared against in-process
predictions. The tests also confirm anonymizer version `1.0.0` and no known
synthetic PII markers in the learned vocabulary.

The model artifact contains the fitted pipeline and vocabulary, not source
training rows. Artifact loading still requires the ACSS package and reviewed
Python dependencies to be present. `skops` trust of the anonymizer class must
remain narrowly scoped; do not switch to unrestricted pickle loading for
untrusted model artifacts.

## Lifecycle metadata

Run and registered-version metadata include, where present:

- `acss.component=classification`
- `acss.task=multilingual_type`
- `acss.dataset.provenance=synthetic`
- `acss.dataset.version=synthetic-v1`
- `acss.model.family`
- `acss.anonymizer.version=1.0.0`
- `acss.code.version` with revision and `+dirty` where applicable
- `acss.code.state`
- `acss.source_run_id` on the registered version
- `acss.validation_metrics` snapshot
- `acss.lifecycle_state`

The local candidate created for this demonstration is
`acss-synthetic-classification-synthetic-v1`, version `1`. It is tagged with
synthetic provenance and has only the `candidate` alias. It has no champion
alias and no business approval record. The Registry API minimum `f1_macro=0.0`
used to exercise registration is a mechanical test precondition, not an ACSS
quality threshold.

## Tests and remaining limitations

Synthetic tests cover logging the complete pipeline, registration on SQLite,
provenance tags, registration without automatic alias assignment, model reload
and prediction equivalence, synthetic champion rejection, controlled approval
bindings, rollback history, and missing-model/threshold failures. Chapter 35
promotion tests use in-memory clients; they do not create a real approval,
change a shared Registry alias, or imply business approval.

Remaining limitations:

- Approval records are explicit, immutable-in-intent metadata bound to a
  version and evaluation, but the repository cannot authenticate the person
  or verify an external approval system.
- Metric minimums are caller-supplied; no ACSS production thresholds are
  approved. Synthetic metrics cannot serve as business gates.
- No production authorization service, audit workflow, or multi-party
  approval mechanism is integrated.
- Registry metadata/alias updates are not transactional and may partially
  complete on backend errors.
- Real datasets, languages, and business behavior have not been evaluated;
  real-data access and training remain blocked by governance requirements.

There is no candidate-to-champion automation. Future serving integration must
require approved real-data evidence, agreed thresholds, and verifiable human
authorization before an explicit champion operation.
