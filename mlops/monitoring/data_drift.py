"""Optional Evidently adapter; callers must provide real reference/current data."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def create_data_drift_report(reference_data: Any, current_data: Any, output_path: str | Path) -> Path:
    """Generate an HTML Evidently report from supplied datasets and return its path.

    This helper does not load application data, schedule checks, or claim production
    drift status. Install ``requirements-monitoring.txt`` to enable it.
    """
    if len(reference_data) == 0 or len(current_data) == 0:
        raise ValueError("reference_data and current_data must both contain rows")
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError as exc:
        raise RuntimeError(
            "Evidently is optional; install requirements-monitoring.txt to create drift reports"
        ) from exc

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    report = Report([DataDriftPreset()])
    result = report.run(reference_data=reference_data, current_data=current_data)
    result.save_html(str(destination))
    return destination
