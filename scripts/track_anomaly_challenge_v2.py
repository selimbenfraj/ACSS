"""Track synthetic Chapter 51 benchmark in a deliberately isolated local store."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlops.mlflow.config import get_config  # noqa: E402
from mlops.mlflow.tracking import (  # noqa: E402
    ensure_experiment,
    log_artifact,
    log_json_artifact,
    log_metrics,
    start_experiment_run,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(*, evaluation_path: str, manifest_path: str, artifact_path: str, store_path: str) -> dict:
    evaluation_file = Path(evaluation_path).resolve()
    manifest_file = Path(manifest_path).resolve()
    model_file = Path(artifact_path).resolve()
    store = Path(store_path).resolve()
    if store.exists():
        raise FileExistsError("refusing to reuse an existing isolated MLflow store")
    if not evaluation_file.is_file() or not manifest_file.is_file() or not model_file.is_file():
        raise FileNotFoundError("required synthetic evaluation inputs are unavailable")
    evaluation = json.loads(evaluation_file.read_text(encoding="utf-16"))
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    model_hash = _sha256(model_file)
    if evaluation.get("artifact_sha256") != model_hash or manifest["isolation_forest"]["artifact"]["sha256"] != model_hash:
        raise ValueError("synthetic candidate artifact does not match its evaluation manifest")
    if evaluation.get("dataset") != "synthetic-only" or manifest["provenance"].get("dataset") != "synthetic-only":
        raise ValueError("only synthetic benchmark results may be tracked by this script")

    store.mkdir(parents=True)
    database_path = store / "mlflow.db"
    tracking_uri = f"sqlite:///{database_path.as_posix()}"
    # Process-local overrides ensure this script cannot write to a configured
    # shared remote or to ACSS's historical .mlflow store.
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    os.environ["ACSS_MLFLOW_LOCAL_STORE"] = str(store)
    os.environ["MLFLOW_EXPERIMENT_ANOMALY"] = "acss-ch51-anomaly-synthetic-v2"
    os.environ.pop("MLFLOW_EXPERIMENT_AUTO_TRIAGE", None)
    os.environ.pop("MLFLOW_EXPERIMENT_RAG", None)
    config = get_config()
    if config.tracking_uri != tracking_uri or config.experiment_name("anomaly") != "acss-ch51-anomaly-synthetic-v2":
        raise RuntimeError("isolated tracking destination was not applied")
    experiment_id = ensure_experiment("anomaly", config)

    metric_values = {}
    for split in ("validation", "test"):
        for policy, metrics in evaluation[f"{split}_metrics"].items():
            for name in ("precision", "recall", "f1", "false_positive_rate", "false_alerts_per_day"):
                value = metrics.get(name)
                if isinstance(value, (int, float)):
                    metric_values[f"{split}_{policy.casefold()}_{name}"] = float(value)
    parameters = {
        "dataset.generator": evaluation["generator_version"],
        "dataset.seed": evaluation["seed"],
        "dataset.size": evaluation["sample_count"],
        "dataset.fingerprint": evaluation["dataset_fingerprint"],
        "feature.schema": evaluation["feature_schema_version"],
        "model.family": "IsolationForest",
        "model.contamination": evaluation["training"]["contamination"],
        "model.random_state": evaluation["training"]["random_state"],
        "train.rows": evaluation["splits"]["training_rows"],
        "validation.range": evaluation["splits"]["validation"],
        "test.range": evaluation["splits"]["test"],
        "selected.policy": evaluation["selected_policy"],
        "artifact.sha256": model_hash,
    }
    tags = {
        "acss.component": "anomaly_detection",
        "acss.task": "synthetic_incident_intelligence",
        "acss.run.kind": "evaluation",
        "acss.dataset.provenance": "synthetic",
        "acss.dataset.version": evaluation["generator_version"],
        "acss.model.family": "IsolationForest",
        "acss.model.provenance": "synthetic_candidate_not_approved",
        "acss.feature.schema": evaluation["feature_schema_version"],
        "acss.code.version": f"git:{evaluation['code_provenance']['revision']}+{evaluation['code_provenance']['working_tree_state']}",
        "acss.validation.selected_policy": evaluation["selected_policy"],
    }
    with start_experiment_run("anomaly", run_name="chapter51-synthetic-challenge-v2", parameters=parameters, tags=tags) as run:
        log_metrics(metric_values)
        log_json_artifact(evaluation, "evaluation/aggregate-report.json")
        log_json_artifact(manifest, "evaluation/detector-manifest.json")
        log_artifact(str(model_file), artifact_path="models/synthetic-candidate")
        run_id = run.info.run_id

    # Verify the isolated store contains the run and retrievable artifact bytes.
    from mlflow import MlflowClient
    client = MlflowClient(tracking_uri=tracking_uri)
    fetched = client.get_run(run_id)
    if fetched.info.experiment_id != experiment_id or fetched.data.metrics != metric_values:
        raise RuntimeError("isolated MLflow run failed metadata verification")
    artifact_entries = client.list_artifacts(run_id, "models/synthetic-candidate")
    if not any(item.path.endswith(model_file.name) for item in artifact_entries):
        raise RuntimeError("candidate artifact is not visible in the isolated run")
    verification_path = store / "artifact-verification"
    verification_path.mkdir()
    downloaded = Path(client.download_artifacts(run_id, f"models/synthetic-candidate/{model_file.name}", str(verification_path)))
    if _sha256(downloaded) != model_hash:
        raise RuntimeError("retrieved synthetic model artifact checksum mismatch")
    if client.search_registered_models():
        raise RuntimeError("unexpected registered models in isolated tracking store")
    return {"tracking_uri": tracking_uri, "experiment_name": config.experiment_name("anomaly"),
            "experiment_id": experiment_id, "run_id": run_id,
            "artifact_path": f"models/synthetic-candidate/{model_file.name}",
            "artifact_sha256": model_hash, "artifact_retrieved_and_verified": True,
            "registry_used": False, "production_alias_created": False,
            "metrics_logged": len(metric_values), "store_path": str(store)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--store", required=True)
    args = parser.parse_args()
    print(json.dumps(run(evaluation_path=args.evaluation, manifest_path=args.manifest,
                         artifact_path=args.artifact, store_path=args.store), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
