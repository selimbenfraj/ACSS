"""Run a chronological anomaly-detector comparison on generated synthetic counts."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import math
import random
import statistics
import time
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.anomaly_detection.detector import EWMA, RobustMAD, RollingZScore  # noqa: E402
from ai_engine.anomaly_detection.evaluate import evaluate_window_predictions, match_incident_intervals  # noqa: E402
from ai_engine.anomaly_detection.train import train_synthetic_isolation_forest  # noqa: E402


FEATURES = ("ticket_count", "high_priority_ratio", "negative_sentiment_ratio", "reopen_rate")


def synthetic_stream(seed: int = 42) -> tuple[list[dict[str, float]], list[int]]:
    rng = random.Random(seed)
    rows: list[dict[str, float]] = []
    labels: list[int] = []
    for index in range(400):
        seasonal = 12 if index % 24 in range(9, 17) else 4
        volume = max(0, round(rng.gauss(seasonal, 2)))
        incident = 300 <= index <= 309 or 350 <= index <= 369
        if 300 <= index <= 309:
            volume += 30
        elif 350 <= index <= 369:
            volume += int(2 + (index - 350) * 1.5)
        high_ratio = min(1.0, rng.betavariate(2, 15) + (0.45 if incident else 0))
        negative_ratio = min(1.0, rng.betavariate(2, 10) + (0.35 if incident else 0))
        reopen_rate = min(1.0, rng.betavariate(1, 20) + (0.2 if incident else 0))
        rows.append({"ticket_count": float(volume), "high_priority_ratio": high_ratio,
                     "negative_sentiment_ratio": negative_ratio, "reopen_rate": reopen_rate})
        labels.append(int(incident))
    return rows, labels


def run(seed: int = 42, artifact: str | None = None) -> dict[str, object]:
    rows, labels = synthetic_stream(seed)
    boundary = 280
    fitted = train_synthetic_isolation_forest(rows[:boundary], feature_names=FEATURES, random_seed=seed)
    history = [row["ticket_count"] for row in rows[:boundary]]
    detectors = (RollingZScore(minimum_history=24, threshold=3), RobustMAD(minimum_history=24, threshold=3.5), EWMA(minimum_history=24, limit=3))
    results: dict[str, object] = {}
    y_test = labels[boundary:]
    latency_samples: dict[str, list[float]] = {}
    for detector in detectors:
        decisions = []
        for index in range(boundary, len(rows)):
            result = detector.evaluate(history[-48:], rows[index]["ticket_count"], evaluated_at=datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=5*index))
            decisions.append(int(bool(result.is_anomaly)))
            latency_samples.setdefault(detector.detector_id, []).append(result.latency_ms)
            history.append(rows[index]["ticket_count"])
        results[detector.detector_id] = evaluate_window_predictions(y_test, decisions)
        history = [row["ticket_count"] for row in rows[:boundary]]
    forest_predictions = []
    forest_scores = []
    for row in rows[boundary:]:
        vector = [[row[name] for name in FEATURES]]
        started = time.perf_counter()
        prediction = int(fitted.detector.estimator.predict(vector)[0] == -1)
        score = -float(fitted.detector.estimator.decision_function(vector)[0])
        latency_samples.setdefault("ISOLATION_FOREST", []).append((time.perf_counter() - started) * 1000)
        forest_predictions.append(prediction)
        forest_scores.append(score)
    results["ISOLATION_FOREST"] = evaluate_window_predictions(y_test, forest_predictions, scores=forest_scores)
    results["ISOLATION_FOREST_PROVENANCE"] = {
        "training_samples": fitted.sample_count, "training_range": [0, boundary - 1],
        "heldout_range": [boundary, len(rows) - 1], "features": list(FEATURES),
        "seed": seed, "dataset_sha256": fitted.dataset_fingerprint,
        "training_seconds": fitted.training_seconds,
    }
    results["DETECTOR_LATENCY_MS"] = {
        name: {
            "sample_count": len(values),
            "median": statistics.median(values),
            "range": [min(values), max(values)],
            "p95": sorted(values)[math.ceil(0.95 * len(values)) - 1] if len(values) >= 100 else None,
        }
        for name, values in latency_samples.items()
    }
    results["INCIDENT_INTERVALS"] = match_incident_intervals(
        [(index, bool(flag)) for index, flag in enumerate(forest_predictions)],
        [(20, 29), (70, 89)],
    )
    if artifact:
        results["artifact_sha256"] = fitted.detector.save_skops(artifact)
    return {"dataset": "synthetic-only", "generator": "acss-anomaly-synthetic-v1", "window_count": len(rows), "train_count": boundary, "test_count": len(rows)-boundary, "incident_window_count_test": sum(y_test), "results": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifact", help="optional local skops candidate path")
    args = parser.parse_args()
    print(json.dumps(run(args.seed, args.artifact), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
