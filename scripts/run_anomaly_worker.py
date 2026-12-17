"""Run the explicitly enabled, single-process Chapter 51 development worker."""

from __future__ import annotations

import argparse
import signal
import threading
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.services.anomaly_worker import run_worker  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval-seconds", type=float, default=15.0)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--window-minutes", type=int, default=None)
    parser.add_argument("--once", action="store_true", help="run one deterministic cycle without enabling the loop")
    args = parser.parse_args()
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda _signum, _frame: stop.set())
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda _signum, _frame: stop.set())
    run_worker(interval_seconds=args.interval_seconds, batch_size=args.batch_size,
               window_minutes=args.window_minutes,
               stop_event=stop, once=args.once)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
