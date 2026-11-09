"""Transparent statistical incident signals derived from persisted ticket data."""
from __future__ import annotations
from datetime import datetime, timedelta, timezone
from collections import Counter
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.models.ticket import Ticket


def detect_ticket_anomalies(db: Session, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    current_start = now - timedelta(hours=1)
    baseline_start = now - timedelta(days=8)
    rows = db.scalars(select(Ticket).where(Ticket.created_at >= baseline_start)).all()

    def utc(value: datetime) -> datetime:
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)

    timestamps = [utc(row.created_at) for row in rows]
    current_count = 0
    buckets: Counter[int] = Counter()
    for value in timestamps:
        age_hours = (now - value).total_seconds() / 3600
        if 0 <= age_hours < 1:
            current_count += 1
        elif 1 <= age_hours < 169:
            buckets[int(age_hours) - 1] += 1
    baseline_counts = [buckets[index] for index in range(168)]
    mean = sum(baseline_counts) / len(baseline_counts) if baseline_counts else 0.0
    variance = sum((value - mean) ** 2 for value in baseline_counts) / len(baseline_counts) if baseline_counts else 0.0
    std = variance ** 0.5
    threshold = max(5.0, mean + 3 * std)
    signals = []
    if len(rows) >= 12 and current_count >= threshold:
        signals.append({
            "id": "ticket-volume-burst",
            "severity": "high" if current_count >= max(10, threshold * 1.8) else "medium",
            "type": "ticket_volume_burst",
            "title": "Unusual ticket-volume increase",
            "description": f"{current_count} tickets were created in the last hour; the prior 7-day hourly average was {mean:.2f}.",
            "observed": current_count,
            "baseline_mean": round(mean, 3),
            "threshold": round(threshold, 3),
            "window_minutes": 60,
        })
    open_critical = db.scalars(select(Ticket).where(Ticket.priority.ilike("critical"), Ticket.status.notilike("resolved"))).all()
    if open_critical:
        signals.append({
            "id": "open-critical-tickets",
            "severity": "high",
            "type": "open_critical_tickets",
            "title": "Open critical-priority tickets",
            "description": f"{len(open_critical)} unresolved critical-priority ticket(s) need human review.",
            "ticket_references": [row.reference for row in open_critical[:20]],
        })
    return {
        "detector": "hourly_volume_zscore_plus_critical_queue",
        "generated_at": now.isoformat(),
        "lookback_hours": 168,
        "signals": signals,
        "data_sufficient_for_volume_baseline": len(rows) >= 12,
        "note": "Statistical operational signals, not a trained anomaly model. Human verification is required.",
    }
