"""Privacy-safe aggregation and causal historical baselines for ticket events."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from statistics import mean, median, stdev
from typing import Iterable


@dataclass(frozen=True)
class TicketSignal:
    """Trusted server-side scalar metadata; intentionally contains no ticket text."""

    ticket_id: str
    created_at: datetime
    lane: str
    service: str | None = None
    category: str | None = None
    priority: str | None = None
    team: str | None = None
    sentiment: str | None = None
    status: str | None = None
    requester_ref: str | None = None
    is_reopened: bool = False


@dataclass(frozen=True)
class WindowFeatures:
    start: datetime
    end: datetime
    lane: str
    service: str | None
    ticket_count: int
    high_priority_count: int
    critical_priority_count: int
    negative_sentiment_count: int
    sentiment_available_count: int
    reopened_count: int
    unresolved_count: int
    unique_requesters: int | None
    categories: dict[str, int]
    teams: dict[str, int]


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(timezone.utc)


def aggregate_window(
    tickets: Iterable[TicketSignal], *, start: datetime, window: timedelta,
    lane: str, service: str | None = None,
) -> WindowFeatures:
    if window.total_seconds() <= 0:
        raise ValueError("window must be positive")
    start = _aware(start)
    end = start + window
    rows = [item for item in tickets if item.lane == lane and item.service == service
            and start <= _aware(item.created_at) < end]
    # One ticket creation contributes once even if its event is replayed.
    by_ticket: dict[str, TicketSignal] = {}
    for item in sorted(rows, key=lambda row: _aware(row.created_at)):
        by_ticket.setdefault(item.ticket_id, item)
    unique_rows = list(by_ticket.values())
    unique = set(by_ticket)
    categories = Counter(item.category for item in unique_rows if item.category)
    teams = Counter(item.team for item in unique_rows if item.team)
    requesters = {item.requester_ref for item in unique_rows if item.requester_ref}
    return WindowFeatures(
        start=start, end=end, lane=lane, service=service, ticket_count=len(unique),
        high_priority_count=len({i.ticket_id for i in unique_rows if i.priority == "HIGH"}),
        critical_priority_count=len({i.ticket_id for i in unique_rows if i.priority == "CRITICAL"}),
        negative_sentiment_count=len({i.ticket_id for i in unique_rows if i.sentiment == "NEGATIVE"}),
        sentiment_available_count=len({i.ticket_id for i in unique_rows if i.sentiment in {"NEGATIVE", "NEUTRAL", "POSITIVE"}}),
        reopened_count=len({i.ticket_id for i in unique_rows if i.is_reopened}),
        unresolved_count=len({i.ticket_id for i in unique_rows if i.status not in {"RESOLVED", "CLOSED"}}),
        unique_requesters=len(requesters) if unique_rows and all(i.requester_ref for i in unique_rows) else None,
        categories=dict(categories), teams=dict(teams),
    )


@dataclass(frozen=True)
class Baseline:
    status: str
    version: str
    sample_count: int
    expected_mean: float | None
    standard_deviation: float | None
    median: float | None
    mad: float | None
    provenance: str = "observed_aggregate_windows"


def historical_baseline(
    history: Iterable[tuple[datetime, float]], *, evaluated_at: datetime,
    minimum_samples: int = 8, lookback: timedelta = timedelta(days=30),
    seasonal_hour: bool = False, version: str = "rolling-v1",
) -> Baseline:
    """Build a baseline strictly from observations before evaluated_at."""
    current = _aware(evaluated_at)
    if minimum_samples < 2 or lookback.total_seconds() <= 0:
        raise ValueError("minimum_samples and lookback must be positive")
    begin = current - lookback
    selected: list[float] = []
    for timestamp, value in history:
        timestamp = _aware(timestamp)
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError("baseline observations must be finite and non-negative")
        if begin <= timestamp < current and (not seasonal_hour or timestamp.hour == current.hour):
            selected.append(number)
    if len(selected) < minimum_samples:
        return Baseline("INSUFFICIENT_HISTORY", version, len(selected), None, None, None, None)
    med = float(median(selected))
    return Baseline(
        "READY", version, len(selected), float(mean(selected)),
        float(stdev(selected)) if len(selected) > 1 else 0.0,
        med, float(median([abs(value - med) for value in selected])),
    )
