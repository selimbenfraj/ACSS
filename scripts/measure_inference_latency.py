"""Reproducible, synthetic-only inference latency measurement.

This script does not train, download, load a production model, or contact any
Registry. It measures the explicitly labelled development dummy path and must
not be interpreted as a production capacity estimate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from backend.app.api.dependencies import SyntheticClassifier  # noqa: E402
from backend.app.services.classification_service import ClassificationService  # noqa: E402

SYNTHETIC_TEXT = "synthetic customer message for latency measurement"


def measure(samples: int) -> dict[str, object]:
    if not 1 <= samples <= 10_000:
        raise ValueError("samples must be between 1 and 10000")
    started = time.perf_counter()
    service = ClassificationService(SyntheticClassifier())
    cold_load_ms = (time.perf_counter() - started) * 1000.0

    latencies: list[float] = []
    for _ in range(samples):
        call_started = time.perf_counter()
        result = service.classify(SYNTHETIC_TEXT)
        latencies.append((time.perf_counter() - call_started) * 1000.0)
        if result.model_name != "acss-synthetic-dummy":
            raise RuntimeError("measurement unexpectedly used a non-dummy classifier")

    ordered = sorted(latencies)
    p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
    total_seconds = sum(latencies) / 1000.0
    return {
        "synthetic_only": True,
        "classifier": "acss-synthetic-dummy",
        "production_capacity_claim": False,
        "samples": samples,
        "cold_load_ms": round(cold_load_ms, 3),
        "warm_median_ms": round(statistics.median(ordered), 3),
        "warm_p95_ms": round(ordered[p95_index], 3),
        "throughput_inferences_per_second": (
            round(samples / total_seconds, 1) if total_seconds > 0 else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=500)
    args = parser.parse_args()
    print(json.dumps(measure(args.samples), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
