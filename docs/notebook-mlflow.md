# Notebook MLflow workflow

## Connect a notebook to MLflow

The MLflow helpers are in `mlops/mlflow/tracking.py`. From a notebook opened at the repository root, use a run context and log aggregate measures and safe metadata:

```python
from mlops.mlflow.tracking import log_metrics, start_experiment_run

with start_experiment_run(
    "auto_triage",
    run_name="my-experiment",
    parameters={
        "dataset_version": "multilingual_split_v1",
        "model_identifier": "FacebookAI/xlm-roberta-base",
    },
) as run:
    # Prepare data, train, and calculate metrics here.
    log_metrics({"f1_macro": measured_macro_f1})

print("MLflow run:", run.info.run_id)
```

When no `MLFLOW_TRACKING_URI` is set, local SQLite metadata and artifacts are stored outside the checkout: `%LOCALAPPDATA%\acss\mlflow` on Windows, or `$XDG_DATA_HOME/acss/mlflow` (defaulting to `~/.local/share/acss/mlflow`) on macOS/Linux. To use a running server, set `MLFLOW_TRACKING_URI` to its URL before starting Jupyter. For example, in PowerShell:

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
jupyter lab
```

Do not log ticket text, customer identifiers, raw rows, or prepared ticket CSVs as MLflow artifacts. Log aggregate metrics and reviewed reports instead. The data-preparation script follows this rule and logs row counts and aggregate quality reports.

The populated notebooks also have an MLflow logging cell at the end:

- `01_data_exploration.ipynb` logs dataset sizes, column counts, and missing-value fractions.
- `03_classification_data_engineering.ipynb` logs aggregate label-audit counts.
- `04_train_test_split.ipynb` logs partition sizes and normalized-text overlap counts.
- `05_multilingual_category_classification.ipynb` creates separate runs for logistic regression, baseline Linear SVM, and tuned Linear SVM, with validation/test metrics and aggregate reports.
- `06_xlm_roberta_classification.ipynb` logs the XLM-R model, measured test metrics, and aggregate reports through the Transformers adapter.

Run the notebook cells in order, then run its final MLflow cell. The notebook setup checks the configured tracking server before starting a run. Empty placeholder notebooks do not log runs until they contain analysis or training work.

## Strip notebook outputs on commit

Install the development dependencies and enable the repository's pre-commit hook once per checkout:

```powershell
python -m pip install -r requirements-dev.txt
pre-commit install
```

When a commit includes a notebook under `notebooks/`, the hook clears saved cell outputs and execution counts. If it changes a notebook, stage the cleaned file and commit again. To clean all notebooks immediately, run:

```powershell
python scripts/clean_notebook_outputs.py notebooks/*.ipynb
```

The hook only strips notebook outputs. It does not delete datasets, model files, or MLflow history; MLflow storage lives outside the checkout by default.
