"""Reproducible MLflow smoke example; this is not an ACSS production model."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from sklearn.datasets import load_iris  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from mlops.evaluation.classification_metrics import evaluate_classification  # noqa: E402
from mlops.mlflow.registry import register_run_model  # noqa: E402
from mlops.mlflow.tracking import (  # noqa: E402
    log_sklearn_model,
    start_experiment_run,
)
from mlops.pipelines.training_pipeline import log_training_evaluation  # noqa: E402


DEMO_MODEL_NAME = "acss-demo-iris-classifier"


def train(
    register: bool = False,
    minimum_macro_f1: float | None = None,
) -> str:
    dataset = load_iris(as_frame=True)
    x_train, x_test, y_train, y_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=0.2,
        random_state=42,
        stratify=dataset.target,
    )
    model = LogisticRegression(max_iter=200, random_state=42)

    with start_experiment_run(
        "auto_triage",
        run_name="demo-iris-logistic-regression",
        parameters={
            "model_name": "LogisticRegression",
            "max_iter": 200,
            "dataset_version": "scikit-learn bundled Iris dataset; demo only",
            "test_size": 0.2,
            "random_state": 42,
            "training_configuration": {"stratify": True, "purpose": "mlflow-smoke-demo"},
        },
        tags={"acss.model_scope": "demonstration-only"},
    ) as run:
        started = time.perf_counter()
        model.fit(x_train, y_train)
        training_duration = time.perf_counter() - started
        result = evaluate_classification(y_test.tolist(), model.predict(x_test).tolist())
        scalar_metrics = {
            name: value
            for name, value in result.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        scalar_metrics["training_duration_seconds"] = training_duration
        log_training_evaluation(
            scalar_metrics,
            json_artifacts={
                "evaluation/classification_results.json": {
                "classification_report": result["classification_report"],
                "confusion_matrix": result["confusion_matrix"],
                "labels": result["labels"],
                "dataset": "scikit-learn bundled Iris dataset; demo only",
                }
            },
        )
        log_sklearn_model(model, input_example=x_train.head(3))
        run_id = run.info.run_id

    if register:
        if minimum_macro_f1 is None:
            raise ValueError("--register requires --minimum-macro-f1")
        version = register_run_model(
            run_id,
            DEMO_MODEL_NAME,
            minimums={"f1_macro": minimum_macro_f1},
        )
        print(f"Registered demo-only model {DEMO_MODEL_NAME} version {version}")
    else:
        print("Model was logged but not registered; pass --register to register the demo model.")
    print(f"MLflow run: {run_id}")
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--register",
        action="store_true",
        help="explicitly register this demo model after its F1 threshold passes",
    )
    parser.add_argument(
        "--minimum-macro-f1",
        type=float,
        help="required validation floor when --register is set",
    )
    arguments = parser.parse_args()
    if arguments.register and arguments.minimum_macro_f1 is None:
        parser.error("--register requires --minimum-macro-f1")
    train(register=arguments.register, minimum_macro_f1=arguments.minimum_macro_f1)


if __name__ == "__main__":
    main()
