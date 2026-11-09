"""Train reproducible multilingual ACSS ticket classifiers from fixed data splits."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from contextlib import nullcontext
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score


ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    "priority": ("multilingual_priority", "priority"),
    "queue": ("multilingual_queue", "queue"),
    "type": ("multilingual_type", "type"),
}


def build_pipeline(seed: int = 42) -> Pipeline:
    # Word n-grams are substantially faster to train than character feature unions,
    # while unicode-aware tokenization keeps multilingual text usable.
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True, strip_accents="unicode")),
        ("classifier", LogisticRegression(C=4.0, max_iter=600, random_state=seed)),
    ])

def read_split(path: Path, target: str) -> tuple[list[str], list[str]]:
    frame = pd.read_csv(path).dropna(subset=["ticket_text", target])
    texts = frame["ticket_text"].astype(str).str.strip()
    keep = texts.str.len() > 0
    return texts[keep].tolist(), frame.loc[keep, target].astype(str).tolist()


def train(output_dir: Path | None = None, seed: int = 42, log_mlflow: bool = False) -> dict:
    output_dir = output_dir or ROOT / "backend" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir = ROOT / "reports" / "models"
    report_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {
        "model_family": "TF-IDF word n-grams + LogisticRegression",
        "dataset": "data/splits/multilingual_{task}/{train,validation,test}.csv",
        "random_state": seed,
        "scikit_learn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "tasks": {},
    }
    for name, (folder, target) in TASKS.items():
        base = ROOT / "data" / "splits" / folder
        x_train, y_train = read_split(base / "train.csv", target)
        x_val, y_val = read_split(base / "validation.csv", target)
        x_test, y_test = read_split(base / "test.csv", target)
        model = build_pipeline(seed)
        if log_mlflow:
            from mlops.mlflow.tracking import start_experiment_run, log_metrics, log_json_artifact, log_sklearn_model
            run_context = start_experiment_run(
                "auto_triage",
                run_name=f"tfidf-logreg-{name}",
                parameters={"task": name, "seed": seed, "model_family": "TF-IDF word n-grams + LogisticRegression", "train_rows": len(x_train), "validation_rows": len(x_val), "test_rows": len(x_test)},
                tags={"component": "ticket_classification", "task": name, "dataset": "fixed_multilingual_split"},
            )
        else:
            run_context = nullcontext(None)
        with run_context as active_run:
            model.fit(x_train, y_train)
            val_pred = model.predict(x_val)
            test_pred = model.predict(x_test)
            metrics = {
                "validation": {
                    "accuracy": float(accuracy_score(y_val, val_pred)),
                    "macro_f1": float(f1_score(y_val, val_pred, average="macro", zero_division=0)),
                },
                "test": {
                    "accuracy": float(accuracy_score(y_test, test_pred)),
                    "macro_f1": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
                    "classification_report": classification_report(y_test, test_pred, output_dict=True, zero_division=0),
                },
                "train_rows": len(x_train), "validation_rows": len(x_val), "test_rows": len(x_test),
                "labels": sorted(set(y_train)),
            }
            if log_mlflow:
                log_metrics({
                    "validation_accuracy": metrics["validation"]["accuracy"],
                    "validation_macro_f1": metrics["validation"]["macro_f1"],
                    "test_accuracy": metrics["test"]["accuracy"],
                    "test_macro_f1": metrics["test"]["macro_f1"],
                })
                log_json_artifact(metrics["test"]["classification_report"], "test_classification_report.json")
                log_sklearn_model(model, input_example=["Synthetic example support request for ACSS model signature"])
                results.setdefault("mlflow_runs", {})[name] = active_run.info.run_id
                print(f"{name}: MLflow run_id={active_run.info.run_id}")
            artifact = output_dir / f"multilingual_{name}.joblib"
            joblib.dump({"pipeline": model, "task": name, "target_column": target, "seed": seed, "metrics": metrics}, artifact, compress=3)
            try:
                artifact_ref = str(artifact.relative_to(ROOT))
            except ValueError:
                artifact_ref = str(artifact.resolve())
            results["tasks"][name] = {**metrics, "artifact": artifact_ref}
            print(f"{name}: validation macro-F1={metrics['validation']['macro_f1']:.4f}; test macro-F1={metrics['test']['macro_f1']:.4f}; saved {artifact}")
    (report_dir / "multilingual_classification_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output_dir / "metadata.json").write_text(json.dumps({k: v for k, v in results.items() if k != "tasks"} | {"tasks": {k: {"artifact": v["artifact"], "validation": v["validation"], "test": v["test"], "labels": v["labels"]} for k, v in results["tasks"].items()}}, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mlflow", action="store_true", help="Log measured runs, metrics, reports and models to configured MLflow tracking server")
    args = parser.parse_args()
    train(args.output_dir, args.seed, log_mlflow=args.mlflow)


if __name__ == "__main__":
    main()
