from ai_engine.anomaly_detection.event_processor import validate_event
from ai_engine.anomaly_detection.service_taxonomy import SERVICE_TAXONOMY_VERSION, suggest_service
from backend.app.models.ticket import TicketEventRecord
from datetime import datetime, timezone


def test_rule_suggestions_are_multilingual_but_not_confirmed():
    result = suggest_service("INTERNAL_IT", text="Le VPN ne se connecte plus")
    assert result.suggestion == "VPN"
    assert result.service_id is None
    assert result.provenance == "RULE_SUGGESTED"
    assert result.taxonomy_version == SERVICE_TAXONOMY_VERSION

    result = suggest_service("EXTERNAL_CUSTOMER", text="Payment failed during renewal")
    assert result.provenance == "UNKNOWN"  # ambiguous signals do not force a service
    assert result.suggestion is None


def test_trusted_assignment_is_lane_checked_and_unknown_events_are_not_grouped():
    result = suggest_service("INTERNAL_IT", existing_service="VPN", existing_provenance="HUMAN_CONFIRMED")
    assert result.service_id == "VPN"
    assert result.provenance == "HUMAN_CONFIRMED"
    try:
        suggest_service("INTERNAL_IT", existing_service="BILLING", existing_provenance="TRUSTED_SOURCE")
    except ValueError as exc:
        assert "lane" in str(exc)
    else:
        raise AssertionError("cross-lane trusted service was accepted")

    event = TicketEventRecord(
        id="event", ticket_id="ticket-1", event_type="TicketCreated",
        occurred_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
        metadata_json={"lane": "INTERNAL_IT", "service_id": "UNSPECIFIED", "service_provenance": "HUMAN_CONFIRMED"},
    )
    first = validate_event(event)[3]
    event.ticket_id = "ticket-2"
    assert first != validate_event(event)[3]
