# Synthetic Classification Baseline

## Scope

This baseline is generated entirely in code by
`scripts/synthetic_classification_baseline.py`. It does not read the ACSS
classification CSVs, `data/splits/`, or any real ticket source. The examples
are artificial, use synthetic reference IDs and reserved-style test values,
and do not represent the size, language mix, difficulty, or label distribution
of ACSS tickets.

The dataset has 48 examples: 12 each for Incident, Request, Problem, and
Change. Each class has examples in French, English, and Arabic. The deterministic
stratified split is 24 train, 12 validation, and 12 test examples. Each split
contains every class and language; sample IDs and complete text values are
disjoint across splits.

| Split | Incident | Request | Problem | Change | French | English | Arabic | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 6 | 6 | 6 | 6 | 8 | 8 | 8 | 24 |
| Validation | 3 | 3 | 3 | 3 | 4 | 4 | 4 | 12 |
| Test | 3 | 3 | 3 | 3 | 4 | 4 | 4 | 12 |

Run from the repository root with:

```powershell
python scripts/synthetic_classification_baseline.py
```

## Pipeline and evaluation

The run uses the existing `train_classifier`, `evaluate_classifier`,
`save_classifier`, and `load_classifier` interfaces. The fitted pipeline is
`PIIAnonymizer → TfidfVectorizer → LinearSVC`. The fixed TF-IDF/SVM configuration
is emitted with the aggregate report. Validation is evaluated first; the
configuration is fixed in the script before final test evaluation. Test data
does not select or tune the model.

The full pipeline is saved only inside a temporary directory, reloaded, and
checked for identical test predictions and anonymizer version `1.0.0`. The
temporary artifact is deleted when the process exits. Synthetic email, URL,
and documentation-IP values are checked for absence from the learned TF-IDF
vocabulary. No model or data is sent to MLflow or an external service.

## Observed synthetic results

The deterministic run produced the following metrics on both validation and
test. These are toy-fixture results, **not ACSS model performance**.

| Split | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation (12) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Test (12) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

For each split, the classification report has precision, recall, and F1 of 1.00
for all four labels, with support 3 each. The confusion matrix, with label
order `Change, Incident, Problem, Request`, is:

```text
[[3, 0, 0, 0],
 [0, 3, 0, 0],
 [0, 0, 3, 0],
 [0, 0, 0, 3]]
```

The pipeline reload preserved all predictions, reported anonymizer version
`1.0.0`, and had zero synthetic PII-token leaks in the fitted vocabulary.
These checks show wiring and persistence on artificial examples only; the
small hand-written corpus is intentionally easy and cannot estimate
generalization to real support requests.

## Future LinearSVC / LogisticRegression comparison

The existing `TfidfSvmConfig` should remain the TF-IDF/SVM configuration for
this first baseline. For a later comparison, use one small experiment config
with an estimator choice (`"linear_svc"` or `"logistic_regression"`), shared
TF-IDF settings, and estimator-specific parameters. Keep the current PII and
TF-IDF preprocessing fixed, and select estimator construction in one existing
pipeline factory only if/when LogisticRegression is implemented. Do not add
XLM-R or a second data/tracking abstraction to that comparison.

## Next step for MLflow

After the synthetic baseline is reviewed, an adapter can log the synthetic
run using the existing tracking interfaces and mark its dataset provenance
explicitly as synthetic. This remains separate from real-data evaluation.
Real ticket evaluation and training remain blocked until governance approval,
access controls, retention/deletion rules, publication rules, and acceptance
thresholds are documented and verified. No synthetic score should be used as
a real-data quality gate.
