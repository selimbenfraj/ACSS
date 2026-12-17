"""Chronological multi-service synthetic Chapter 51 benchmark, version 2."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import sklearn  # noqa: E402
import skops  # noqa: E402
from ai_engine.anomaly_detection.detector import EWMA, RobustMAD, RollingZScore  # noqa: E402
from ai_engine.anomaly_detection.evaluate import evaluate_window_predictions  # noqa: E402
from ai_engine.anomaly_detection.train import train_synthetic_isolation_forest  # noqa: E402

FEATURES = ("ticket_count", "high_priority_ratio", "negative_sentiment_ratio", "reopen_rate")
GENERATOR_VERSION = "acss-anomaly-challenge-v2"
FEATURE_SCHEMA_VERSION = "acss-window-features-v2"
SERVICES = {
    "INTERNAL_IT": {"VPN": 2.8, "NETWORK": 4.5},
    "EXTERNAL_CUSTOMER": {"BILLING": 8.0, "PAYMENT": 2.2},
}
# (scope, start, end, type); indices are service-local five-minute windows.
INCIDENTS = [
    ("VPN", 3400, 3408, "sudden_spike"), ("NETWORK", 3600, 3640, "gradual_degradation"),
    ("BILLING", 3800, 3820, "sustained_increase"), ("PAYMENT", 4100, 4103, "short_spike"),
    ("VPN", 4600, 4605, "short_spike"), ("NETWORK", 5000, 5050, "gradual_degradation"),
    ("BILLING", 5200, 5220, "sustained_increase"), ("PAYMENT", 5500, 5520, "low_volume_degradation"),
    ("VPN", 5700, 5710, "simultaneous_independent"), ("BILLING", 5700, 5710, "simultaneous_independent"),
]
TRAIN_END = 3024
VALIDATION_END = 4234
TOTAL_WINDOWS = 21 * 24 * 12


def _interval_map():
    result = {service: [] for lane in SERVICES.values() for service in lane}
    for service, start, end, kind in INCIDENTS:
        result[service].append((start, end, kind))
    return result


def generate_dataset(seed: int = 42) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    incidents = _interval_map()
    dataset: dict[str, list[dict]] = {}
    for lane, service_rates in SERVICES.items():
        for service, base_rate in service_rates.items():
            rows = []
            for index in range(TOTAL_WINDOWS):
                hour = (index // 12) % 24
                seasonal_factor = 1.9 if 8 <= hour < 19 else 0.55
                mean_volume = base_rate * seasonal_factor
                active = [(start, end, kind) for start, end, kind in incidents[service] if start <= index <= end]
                incident_kind = active[0][2] if active else None
                progress = next(((index - start) / max(1, end - start) for start, end, _kind in active), 0.0)
                factor = 1.0
                if incident_kind in {"sudden_spike", "short_spike", "simultaneous_independent"}:
                    factor = 5.5
                elif incident_kind == "gradual_degradation":
                    factor = 1.25 + 2.2 * progress
                elif incident_kind == "sustained_increase":
                    factor = 3.0
                elif incident_kind == "low_volume_degradation":
                    factor = 0.25
                volume = max(0, round(rng.gauss(mean_volume * factor, max(0.8, mean_volume * 0.22))))
                if not active and index % 127 == 0:
                    volume = 0  # complete zero-volume window, distinct from missing coverage
                denominator = max(volume, 1)
                priority_ratio = min(1.0, rng.betavariate(2, 18) + (0.48 if active else 0.0))
                sentiment_ratio = min(1.0, rng.betavariate(2, 14) + (0.42 if active else 0.0))
                reopen_rate = min(1.0, rng.betavariate(1, 24) + (0.22 if active else 0.0))
                complete = index % 857 != 0  # explicit missing ingestion coverage fixture
                rows.append({
                    "index": index, "lane": lane, "service": service,
                    "timestamp": (datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=5 * index)).isoformat(),
                    "features": {"ticket_count": float(volume), "high_priority_ratio": priority_ratio,
                                 "negative_sentiment_ratio": sentiment_ratio, "reopen_rate": reopen_rate},
                    "label": int(bool(active)), "incident_type": incident_kind,
                    "coverage": "COMPLETE" if complete else "MISSING_DATA",
                    "synthetic_priority_count": round(priority_ratio * denominator),
                    "synthetic_negative_count": round(sentiment_ratio * denominator),
                })
            dataset[service] = rows
    return dataset


def _metrics(rows: list[dict], predictions: list[int], scores: list[float] | None = None) -> dict:
    selected = [(row, pred, score) for row, pred, score in zip(rows, predictions, scores or [None] * len(rows), strict=True)
                if row["coverage"] == "COMPLETE"]
    y_true = [row["label"] for row, _pred, _score in selected]
    y_pred = [pred for _row, pred, _score in selected]
    y_score = [score for _row, _pred, score in selected] if scores is not None else None
    result = evaluate_window_predictions(y_true, y_pred, scores=y_score)
    result["sample_count"] = len(selected)
    result["positive_windows"] = sum(y_true)
    result["complete_days"] = len(selected) / (24 * 12)
    result["false_alerts_per_day"] = result["confusion_matrix"]["fp"] / max(result["complete_days"], 1e-12)
    return result


def _detector_predictions(dataset: dict[str, list[dict]], forest, split_start: int, split_end: int):
    names = ("STATISTICAL_QUORUM", "ISOLATION_FOREST", "EWMA", "COMBINED_IF_AND_EWMA")
    output = {name: {service: [] for service in dataset} for name in names}
    disagreement = {service: 0 for service in dataset}
    for service, rows in dataset.items():
        history: list[float] = []
        for row in rows[:split_end]:
            index = row["index"]
            features = row["features"]
            if index < split_start:
                if row["coverage"] == "COMPLETE":
                    history.append(features["ticket_count"])
                continue
            if row["coverage"] != "COMPLETE":
                output["STATISTICAL_QUORUM"][service].append((row, 0, None))
                output["ISOLATION_FOREST"][service].append((row, 0, None))
                output["EWMA"][service].append((row, 0, None))
                output["COMBINED_IF_AND_EWMA"][service].append((row, 0, None))
                continue
            start = datetime.fromisoformat(row["timestamp"])
            z = RollingZScore(minimum_history=24).evaluate(history[-48:], features["ticket_count"], evaluated_at=start)
            mad = RobustMAD(minimum_history=24).evaluate(history[-48:], features["ticket_count"], evaluated_at=start)
            ewma = EWMA(minimum_history=24).evaluate(history[-48:], features["ticket_count"], evaluated_at=start)
            forest_result = forest.evaluate_features(features, evaluated_at=start)
            stat_decisions = [bool(item.is_anomaly) for item in (z, mad, ewma) if item.is_anomaly is not None]
            stat = int(sum(stat_decisions) >= 2) if len(stat_decisions) >= 2 else 0
            if_decision = int(bool(forest_result.is_anomaly))
            ewma_decision = int(bool(ewma.is_anomaly))
            disagreement[service] += int(if_decision != ewma_decision)
            output["STATISTICAL_QUORUM"][service].append((row, stat, None))
            output["ISOLATION_FOREST"][service].append((row, if_decision, -float(forest_result.score or 0.0)))
            output["EWMA"][service].append((row, ewma_decision, float(ewma.score or 0.0)))
            output["COMBINED_IF_AND_EWMA"][service].append((row, int(if_decision and ewma_decision), None))
            history.append(features["ticket_count"])
    return output, disagreement


def _aggregate(output_for_method: dict[str, list[tuple[dict, int, float | None]]]) -> dict:
    rows = [item[0] for service_rows in output_for_method.values() for item in service_rows]
    preds = [item[1] for service_rows in output_for_method.values() for item in service_rows]
    scores = [item[2] for service_rows in output_for_method.values() for item in service_rows]
    has_scores = all(score is not None for row, score in zip(rows, scores, strict=True) if row["coverage"] == "COMPLETE")
    return _metrics(rows, preds, [float(score or 0.0) for score in scores] if has_scores else None)


def _incident_metrics(output_for_method: dict[str, list[tuple[dict, int, float | None]]], split_start: int, split_end: int) -> dict:
    detected = missed = duplicate_alerts = incident_count = 0
    delays: list[int] = []
    for service, service_rows in output_for_method.items():
        indexed = {row["index"]: pred for row, pred, _score in service_rows if row["coverage"] == "COMPLETE"}
        for incident_service, start, end, _kind in INCIDENTS:
            if incident_service != service or end < split_start or start >= split_end:
                continue
            incident_count += 1
            first, last = max(start, split_start), min(end, split_end - 1)
            alerts = [index for index in range(first, last + 1) if indexed.get(index, 0)]
            if alerts:
                detected += 1
                delays.append(alerts[0] - start)
                duplicate_alerts += max(0, len(alerts) - 1)
            else:
                missed += 1
    return {"incident_count": incident_count, "detected_incidents": detected,
            "missed_incidents": missed, "detection_rate": detected / incident_count if incident_count else None,
            "detection_delay_windows": delays,
            "median_detection_delay_windows": sorted(delays)[len(delays) // 2] if delays else None,
            "extra_anomaly_windows_inside_incidents": duplicate_alerts,
            "extra_anomaly_windows_per_detected_incident": duplicate_alerts / max(detected, 1)}


def run(seed: int = 42, artifact: str | None = None) -> dict:
    dataset = generate_dataset(seed)
    training = [row["features"] for rows in dataset.values() for row in rows[:TRAIN_END]
                if row["coverage"] == "COMPLETE" and row["label"] == 0]
    trained = train_synthetic_isolation_forest(training, feature_names=FEATURES, random_seed=seed, contamination=0.04)
    validation_predictions, validation_disagreement = _detector_predictions(dataset, trained.detector, TRAIN_END, VALIDATION_END)
    validation_metrics = {name: _aggregate(by_service) for name, by_service in validation_predictions.items()}
    selected = sorted(validation_metrics, key=lambda name: (
        -float(validation_metrics[name]["f1"]), float(validation_metrics[name]["false_alerts_per_day"]), name
    ))[0]
    # One frozen trained estimator, thresholds, and selection rule are applied to held-out time.
    test_predictions, test_disagreement = _detector_predictions(dataset, trained.detector, VALIDATION_END, TOTAL_WINDOWS)
    test_metrics = {name: _aggregate(by_service) for name, by_service in test_predictions.items()}
    validation_by_service = {name: {service: _aggregate({service: rows}) for service, rows in by_service.items()}
                             for name, by_service in validation_predictions.items()}
    test_by_service = {name: {service: _aggregate({service: rows}) for service, rows in by_service.items()}
                       for name, by_service in test_predictions.items()}
    incident_counts = {split: sum(
        1 for _service, start, end, _kind in INCIDENTS
        if (start < edge and end >= begin)
    ) for split, begin, edge in (("train", 0, TRAIN_END), ("validation", TRAIN_END, VALIDATION_END), ("test", VALIDATION_END, TOTAL_WINDOWS))}
    result = {
        "dataset": "synthetic-only", "generator_version": GENERATOR_VERSION,
        "seed": seed, "service_count": sum(map(len, SERVICES.values())),
        "samples_per_service": TOTAL_WINDOWS, "sample_count": TOTAL_WINDOWS * sum(map(len, SERVICES.values())),
        "feature_schema_version": FEATURE_SCHEMA_VERSION, "features": list(FEATURES),
        "dataset_fingerprint": hashlib.sha256(json.dumps(dataset, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "splits": {"train": [0, TRAIN_END - 1], "validation": [TRAIN_END, VALIDATION_END - 1], "test": [VALIDATION_END, TOTAL_WINDOWS - 1],
                   "training_rows": trained.sample_count, "validation_incidents": incident_counts["validation"], "test_incidents": incident_counts["test"]},
        "training": {"random_state": seed, "contamination": 0.04, "seconds": trained.training_seconds,
                     "fingerprint": trained.dataset_fingerprint},
        "validation_metrics": validation_metrics, "selected_policy": selected,
        "validation_metrics_by_service": validation_by_service,
        "selection_rule": "highest validation F1, then fewer false alerts/day, then lexical policy name",
        "test_metrics": test_metrics, "test_selected_policy": test_metrics[selected],
        "test_metrics_by_service": test_by_service,
        "validation_incident_metrics": {name: _incident_metrics(by_service, TRAIN_END, VALIDATION_END) for name, by_service in validation_predictions.items()},
        "test_incident_metrics": {name: _incident_metrics(by_service, VALIDATION_END, TOTAL_WINDOWS) for name, by_service in test_predictions.items()},
        "detector_disagreement": {"validation_if_vs_ewma": sum(validation_disagreement.values()), "test_if_vs_ewma": sum(test_disagreement.values())},
        "coverage": {"missing_windows": sum(row["coverage"] == "MISSING_DATA" for rows in dataset.values() for row in rows),
                     "valid_zero_volume_windows": sum(row["features"]["ticket_count"] == 0 and row["coverage"] == "COMPLETE" for rows in dataset.values() for row in rows)},
        "incident_types": sorted({item[3] for item in INCIDENTS}),
        "runtime_versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scikit_learn": sklearn.__version__, "skops": skops.__version__},
        "generator_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    code_files = (
        Path(__file__), ROOT / "ai_engine/anomaly_detection/detector.py",
        ROOT / "ai_engine/anomaly_detection/train.py",
        ROOT / "ai_engine/anomaly_detection/feature_engineering.py",
    )
    result["training_code_sha256"] = hashlib.sha256(b"".join(path.read_bytes() for path in code_files)).hexdigest()
    if artifact:
        result["artifact_sha256"] = trained.detector.save_skops(artifact)
        result["artifact_path"] = str(Path(artifact).resolve())
    try:
        revision = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    result["code_provenance"] = {"revision": revision, "working_tree_state": "working-tree-modified" if dirty else "clean" if dirty is False else "unavailable"}
    return result


def build_manifest(result: dict, artifact_path: str) -> dict:
    if not result.get("artifact_sha256"):
        raise ValueError("manifest generation requires a saved candidate artifact")
    return {
        "schema_version": "acss-anomaly-config-v2",
        "runtime_feature_schema_version": FEATURE_SCHEMA_VERSION,
        "implementation_version": "chapter51-dev-0.2.0",
        "provenance": {
            "dataset": "synthetic-only", "generator": result["generator_version"],
            "seed": result["seed"], "dataset_sha256": result["dataset_fingerprint"],
            "source_revision": result["code_provenance"]["revision"],
            "working_tree_state": result["code_provenance"]["working_tree_state"],
            "training_code_sha256": result["training_code_sha256"],
            "runtime_versions": result["runtime_versions"],
            "train_split": result["splits"]["train"], "validation_split": result["splits"]["validation"],
            "heldout_test_split": result["splits"]["test"],
            "training_rows": result["splits"]["training_rows"],
        },
        "isolation_forest": {
            "identifier": "ISOLATION_FOREST", "version": "2.0.0",
            "parameters": {"contamination": 0.04, "random_state": result["seed"]},
            "features": list(FEATURES),
            "preprocessing": "finite numeric v2 window aggregates; ordered columns; no text or labels",
            "missing_value_handling": "MISSING_DATA windows excluded; missing numeric features rejected",
            "artifact": {"path": str(Path(artifact_path).resolve()), "format": "skops",
                         "sha256": result["artifact_sha256"],
                         "provenance_status": "synthetic_candidate_not_approved_for_serving",
                         "loader_trust_allowlist": ["sklearn.tree._tree.Tree"]},
            "validation": result["validation_metrics"][result["selected_policy"]],
            "heldout_test": result["test_metrics"]["ISOLATION_FOREST"],
        },
        "development_policy": {"version": "if-ewma-and-v2", "selected_on_validation": result["selected_policy"],
                               "selection_rule": result["selection_rule"], "configuration_is_not_business_approved": True,
                               "raw_detector_scores_are_probabilities": False},
        "comparisons": {"validation": result["validation_metrics"], "test": result["test_metrics"],
                        "validation_incidents": result["validation_incident_metrics"],
                        "test_incidents": result["test_incident_metrics"]},
        "coverage": result["coverage"], "runtime_measurement": {"device": "CPU", "training_seconds": result["training"]["seconds"],
            "scope": "synthetic in-process evaluation; no production capacity claim"},
        "tracking": {"mlflow_used": False, "registry_used": False, "production_alias_created": False},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifact")
    parser.add_argument("--manifest-output")
    args = parser.parse_args()
    if args.artifact and Path(args.artifact).exists():
        parser.error("refusing to overwrite an existing candidate artifact; choose a new versioned path")
    result = run(args.seed, args.artifact)
    if args.manifest_output:
        if not args.artifact:
            parser.error("--manifest-output requires --artifact")
        Path(args.manifest_output).write_text(json.dumps(build_manifest(result, args.artifact), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
