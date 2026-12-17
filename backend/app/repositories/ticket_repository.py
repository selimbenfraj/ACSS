"""Transactional persistence operations for tickets and their audit trail."""

from __future__ import annotations

from hashlib import sha256
import json
from datetime import datetime, timezone
from collections import Counter

from sqlalchemy import Select, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from backend.app.models.ticket import AgentDecision, Ticket, TicketEventRecord, TicketTriage
from backend.app.schemas.tickets import SupportLane, TicketStatus
from ai_engine.anomaly_detection.service_taxonomy import SERVICES, suggest_service


class TicketNotFound(LookupError):
    """No ticket exists for the requested identifier."""


class TicketConflict(RuntimeError):
    """An idempotency key or optimistic version conflicts with stored state."""


class InvalidTicketTransition(ValueError):
    """A ticket status transition is not allowed by the lifecycle contract."""


ALLOWED_TRANSITIONS: dict[TicketStatus, frozenset[TicketStatus]] = {
    TicketStatus.OPEN: frozenset({TicketStatus.TRIAGED, TicketStatus.IN_PROGRESS, TicketStatus.CLOSED}),
    TicketStatus.TRIAGED: frozenset({TicketStatus.IN_PROGRESS, TicketStatus.CLOSED}),
    TicketStatus.IN_PROGRESS: frozenset({TicketStatus.WAITING_FOR_REQUESTER, TicketStatus.RESOLVED, TicketStatus.CLOSED}),
    TicketStatus.WAITING_FOR_REQUESTER: frozenset({TicketStatus.IN_PROGRESS, TicketStatus.RESOLVED, TicketStatus.CLOSED}),
    TicketStatus.RESOLVED: frozenset({TicketStatus.CLOSED, TicketStatus.IN_PROGRESS}),
    TicketStatus.CLOSED: frozenset(),
}


def request_digest(payload: dict) -> str:
    stable = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(stable.encode("utf-8")).hexdigest()


class TicketRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, payload: dict, *, idempotency_key: str | None = None) -> tuple[Ticket, bool]:
        digest = request_digest(payload)
        if idempotency_key:
            existing = self.session.scalar(select(Ticket).where(Ticket.idempotency_key == idempotency_key))
            if existing is not None:
                if existing.request_digest != digest:
                    raise TicketConflict("Idempotency key was already used for a different ticket")
                return existing, False
        lane = SupportLane(payload["lane"]).value
        service = suggest_service(lane, text=f"{payload['subject']}\n{payload['description']}")
        ticket = Ticket(
            lane=lane,
            language_code=payload.get("language_code"),
            subject=payload["subject"],
            description=payload["description"],
            requester_ref=payload.get("requester_ref"),
            affected_users=payload.get("affected_users"),
            idempotency_key=idempotency_key,
            request_digest=digest if idempotency_key else None,
            service_id=None,
            service_provenance="UNKNOWN",
            ai_service_suggestion=service.suggestion,
        )
        self.session.add(ticket)
        self.session.flush()
        self._event(ticket.id, "TicketCreated", {"lane": ticket.lane})
        try:
            self.session.commit()
        except IntegrityError:
            self.session.rollback()
            if idempotency_key:
                existing = self.session.scalar(select(Ticket).where(Ticket.idempotency_key == idempotency_key))
                if existing is not None and existing.request_digest == digest:
                    return existing, False
            raise TicketConflict("Ticket creation conflicted with an existing request") from None
        self.session.refresh(ticket)
        return ticket, True

    def get(self, ticket_id: str) -> Ticket:
        ticket = self.session.scalar(
            select(Ticket).options(selectinload(Ticket.triages), selectinload(Ticket.decisions))
            .where(Ticket.id == ticket_id)
        )
        if ticket is None:
            raise TicketNotFound("Ticket was not found")
        return ticket

    def list(
        self, *, lane: SupportLane | None = None, status: TicketStatus | None = None,
        priority: str | None = None, assigned_team: str | None = None,
        page: int = 1, page_size: int = 50,
    ) -> tuple[list[Ticket], int]:
        query: Select[tuple[Ticket]] = select(Ticket)
        filters = []
        if lane is not None:
            filters.append(Ticket.lane == lane.value)
        if status is not None:
            filters.append(Ticket.status == status.value)
        if priority is not None:
            filters.append(Ticket.approved_priority == priority)
        if assigned_team is not None:
            filters.append(Ticket.assigned_team == assigned_team)
        if filters:
            query = query.where(*filters)
        total = self.session.scalar(select(func.count()).select_from(query.subquery())) or 0
        items = list(self.session.scalars(query.order_by(Ticket.created_at.desc()).offset((page - 1) * page_size).limit(page_size)))
        return items, int(total)

    def patch(self, ticket_id: str, changes: dict, *, expected_version: int) -> Ticket:
        ticket = self.get(ticket_id)
        previous_status = ticket.status
        if ticket.version != expected_version:
            raise TicketConflict("Ticket version is stale; reload before updating")
        update_values = {"version": expected_version + 1, "updated_at": datetime.now(timezone.utc)}
        if "status" in changes and changes["status"] is not None:
            target = TicketStatus(changes["status"])
            current = TicketStatus(ticket.status)
            if target != current and target not in ALLOWED_TRANSITIONS[current]:
                raise InvalidTicketTransition(f"Cannot transition ticket from {current.value} to {target.value}")
            update_values["status"] = target.value
        for name in ("assigned_team", "assigned_agent_ref"):
            if name in changes:
                update_values[name] = changes[name]
        result = self.session.execute(
            update(Ticket)
            .where(Ticket.id == ticket_id, Ticket.version == expected_version)
            .values(**update_values)
        )
        if result.rowcount != 1:
            self.session.rollback()
            raise TicketConflict("Ticket version changed during update; reload before retrying")
        if update_values.get("status") == TicketStatus.RESOLVED.value:
            self._event(ticket_id, "TicketResolved", {"status": TicketStatus.RESOLVED.value})
        elif previous_status == TicketStatus.RESOLVED.value and update_values.get("status") == TicketStatus.IN_PROGRESS.value:
            self._event(ticket_id, "TicketReopened", {"status": TicketStatus.IN_PROGRESS.value})
        elif changes.get("assigned_team") or changes.get("assigned_agent_ref"):
            self._event(ticket_id, "TicketAssigned", {"assigned": True})
        else:
            self._event(ticket_id, "TicketUpdated", {"attributes": sorted(changes)})
        self.session.commit()
        self.session.expire_all()
        return self.get(ticket_id)

    def add_triage(self, ticket_id: str, recommendation: dict, *, duration_ms: float, requires_manual_review: bool) -> TicketTriage:
        ticket = self.get(ticket_id)
        triage = TicketTriage(ticket_id=ticket.id, recommendation=recommendation, duration_ms=duration_ms, requires_manual_review=requires_manual_review)
        self.session.add(triage)
        self.session.flush()
        ticket.status = TicketStatus.TRIAGED.value if ticket.status == TicketStatus.OPEN.value else ticket.status
        ticket.version += 1
        self._event(ticket.id, "TicketTriaged", {"triage_id": triage.id, "manual_review": requires_manual_review})
        self.session.commit()
        self.session.refresh(triage)
        return triage

    def latest_triage(self, ticket_id: str) -> TicketTriage | None:
        self.get(ticket_id)
        return self.session.scalar(select(TicketTriage).where(TicketTriage.ticket_id == ticket_id).order_by(TicketTriage.created_at.desc()).limit(1))

    def add_decision(self, ticket_id: str, *, triage_id: str | None, attribute: str, action: str, original: str | None, final: str | None, reason: str | None, agent_ref: str) -> AgentDecision:
        ticket = self.get(ticket_id)
        if triage_id is not None:
            source_triage = self.session.get(TicketTriage, triage_id)
            if source_triage is None or source_triage.ticket_id != ticket_id:
                raise TicketConflict("Triage record does not belong to the ticket")
        if action == "ACCEPT" and original is None:
            raise TicketConflict("There is no recommendation to accept")
        if action == "OVERRIDE" and not final:
            raise TicketConflict("Override requires a final value")
        if action == "OVERRIDE":
            allowed = {
                "category": {"Incident", "Request", "Problem", "Change"},
                "priority": {"LOW", "MEDIUM", "HIGH", "CRITICAL"},
                "sentiment": {"POSITIVE", "NEUTRAL", "NEGATIVE", "UNKNOWN"},
            }
            if attribute in allowed and final not in allowed[attribute]:
                raise TicketConflict("Final value is outside the supported attribute contract")
            if attribute == "service_id" and final not in SERVICES[ticket.lane]:
                raise TicketConflict("Final service is outside the supported lane taxonomy")
        if action == "REJECT" and final is not None:
            raise TicketConflict("Rejected recommendations cannot set a final value")
        chosen = original if action == "ACCEPT" else final if action == "OVERRIDE" else None
        if attribute == "service_id" and chosen is not None and chosen not in SERVICES[ticket.lane]:
            raise TicketConflict("Selected service is outside the supported lane taxonomy")
        decision = AgentDecision(
            ticket_id=ticket_id, triage_id=triage_id, attribute=attribute, action=action,
            original_recommendation=original, final_value=chosen, override_reason=reason,
            agent_ref=agent_ref,
        )
        if chosen is not None:
            target = {"category": "approved_category", "priority": "approved_priority", "assigned_team": "assigned_team", "sentiment": "approved_sentiment", "service_id": "service_id"}[attribute]
            setattr(ticket, target, chosen)
            if attribute == "service_id":
                ticket.service_provenance = "HUMAN_CONFIRMED"
                if chosen != "UNSPECIFIED":
                    from ai_engine.anomaly_detection.event_processor import register_monitor_scope
                    register_monitor_scope(
                        self.session, lane=ticket.lane, service_key=chosen,
                        active_from=datetime.now(timezone.utc),
                    )
        ticket.version += 1
        self.session.add(decision)
        self._event(ticket_id, "AgentRecommendationOverridden" if action == "OVERRIDE" else "AgentRecommendationReviewed", {"attribute": attribute, "action": action})
        self.session.commit()
        self.session.refresh(decision)
        return decision

    def aggregate_metrics(self) -> dict[str, object]:
        lanes = dict(self.session.execute(select(Ticket.lane, func.count()).group_by(Ticket.lane)).all())
        statuses = dict(self.session.execute(select(Ticket.status, func.count()).group_by(Ticket.status)).all())
        triages = int(self.session.scalar(select(func.count()).select_from(TicketTriage)) or 0)
        manual = int(self.session.scalar(select(func.count()).select_from(TicketTriage).where(TicketTriage.requires_manual_review.is_(True))) or 0)
        decisions = int(self.session.scalar(select(func.count()).select_from(AgentDecision)) or 0)
        overrides = int(self.session.scalar(select(func.count()).select_from(AgentDecision).where(AgentDecision.action == "OVERRIDE")) or 0)
        recommendations = list(self.session.scalars(select(TicketTriage.recommendation)))
        distributions = {name: Counter() for name in ("category", "priority", "routing", "sentiment")}
        statuses_by_capability: Counter[str] = Counter()
        for recommendation in recommendations:
            for name, value in recommendation.items():
                if name not in distributions or not isinstance(value, dict):
                    continue
                statuses_by_capability[f"{name}:{value.get('status', 'UNKNOWN')}"] += 1
                choice = value.get("value", value.get("team"))
                if isinstance(choice, str) and choice:
                    distributions[name][choice] += 1
        average_triage_ms = self.session.scalar(select(func.avg(TicketTriage.duration_ms)))
        return {
            "ticket_count_by_lane": lanes,
            "ticket_count_by_status": statuses,
            "triage_count": triages,
            "manual_review_count": manual,
            "agent_decision_count": decisions,
            "agent_override_count": overrides,
            "agent_override_rate": round(overrides / max(decisions, 1), 6),
            "triage_average_latency_ms": round(float(average_triage_ms), 3) if average_triage_ms is not None else None,
            "category_recommendations": dict(distributions["category"]),
            "priority_recommendations": dict(distributions["priority"]),
            "routing_recommendations": dict(distributions["routing"]),
            "sentiment_recommendations": dict(distributions["sentiment"]),
            "capability_status_counts": dict(statuses_by_capability),
        }

    def _event(self, ticket_id: str, event_type: str, metadata: dict) -> None:
        # Persist only a fixed, content-free server snapshot with the event. This
        # gives downstream time-window consumers event-time attributes without
        # re-reading a possibly newer mutable ticket row.
        ticket_lane = self.session.scalar(select(Ticket.lane).where(Ticket.id == ticket_id))
        safe = {
            key: value for key, value in metadata.items()
            if key in {"triage_id", "manual_review", "attribute", "action", "assigned"}
            and isinstance(value, (str, int, float, bool, type(None)))
        }
        if ticket_lane in {SupportLane.INTERNAL_IT.value, SupportLane.EXTERNAL_CUSTOMER.value}:
            safe["lane"] = ticket_lane
        snapshot = self.session.execute(select(
            Ticket.approved_category, Ticket.approved_priority, Ticket.assigned_team,
            Ticket.approved_sentiment, Ticket.status, Ticket.service_id,
            Ticket.service_provenance, Ticket.ai_service_suggestion,
        ).where(Ticket.id == ticket_id)).one_or_none()
        if snapshot is not None:
            safe.update({
                "category": snapshot.approved_category,
                "priority": snapshot.approved_priority,
                "routing_team": snapshot.assigned_team,
                "sentiment": snapshot.approved_sentiment,
                "status": snapshot.status,
                "service_id": snapshot.service_id,
                "service_provenance": snapshot.service_provenance,
                "ai_service_suggestion": snapshot.ai_service_suggestion,
            })
        self.session.add(TicketEventRecord(ticket_id=ticket_id, event_type=event_type, metadata_json=safe))
