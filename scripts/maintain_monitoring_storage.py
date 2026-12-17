"""Explicitly prune expired local monitoring aggregates in bounded batches."""

from __future__ import annotations

import argparse

from backend.app.monitoring.storage import SQLiteMonitoringStore


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-batches",
        type=int,
        default=10,
        help="maximum number of bounded delete transactions (default: 10)",
    )
    args = parser.parse_args()
    if args.max_batches < 1:
        parser.error("--max-batches must be positive")

    store = SQLiteMonitoringStore()
    store.initialize()
    if store.retention_days == 0:
        print("Monitoring retention is disabled; no rows were deleted.")
        return 0

    removed = 0
    batches = 0
    while batches < args.max_batches:
        count = store.prune_expired(
            retention_days=store.retention_days,
            batch_size=store.retention_batch_size,
        )
        if count == 0:
            break
        removed += count
        batches += 1
    print(f"Expired monitoring aggregates deleted: {removed} ({batches} batches).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
