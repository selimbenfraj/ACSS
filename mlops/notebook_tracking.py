"""Small setup helper for notebooks that log to the ACSS MLflow server."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


def setup_notebook_tracking(project_root: str | Path) -> str:
    """Set the default tracking URI and fail early if its server is unavailable."""
    root = Path(project_root).expanduser().resolve()
    if not (root / "mlops" / "mlflow" / "tracking.py").is_file():
        raise RuntimeError(f"Not an ACSS project root: {root}")

    tracking_uri = os.environ.setdefault(
        "MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"
    ).rstrip("/")
    if tracking_uri.startswith(("http://", "https://")):
        try:
            with urlopen(f"{tracking_uri}/health", timeout=3) as response:
                response.read()
        except (OSError, URLError) as exc:
            raise RuntimeError(
                f"MLflow is not reachable at {tracking_uri}. Start the tracking server and retry."
            ) from exc
    return tracking_uri
