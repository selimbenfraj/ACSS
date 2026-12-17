from datetime import datetime, timezone

from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session
import pytest

from backend.app.database.session import TicketBase
from backend.app.models.ticket import TicketEventRecord
from backend.app.repositories.ticket_repository import (
    InvalidTicketTransition,
    TicketConflict,
    TicketRepository,
)
from backend.app.schemas.tickets import CapabilityStatus, CategoryRecommendation, SupportLane, TicketStatus
from backend.app.services.ticket_triage import RoutingPolicy, TicketInput, TriageOrchestrator
from backend.app.database.session import ticket_database_url
from scripts.bootstrap_ticket_db import bootstrap_schema


def _repository():
    engine = create_engine("sqlite://")
    TicketBase.metadata.create_all(engine)
    return engine, Session(engine)


def test_ticket_create_idempotency_and_lane_filtering():
    engine, session = _repository()
    repo = TicketRepository(session)
    payload = {"lane": "INTERNAL_IT", "subject": "VPN", "description": "Synthetic access issue", "requester_ref": None, "affected_users": 3}
    first, created = repo.create(payload, idempotency_key="request-1")
    same, replayed = repo.create(payload, idempotency_key="request-1")
    assert created is True and replayed is False
    assert first.id == same.id
    assert repo.list(lane=SupportLane.INTERNAL_IT)[1] == 1
    assert repo.list(lane=SupportLane.EXTERNAL_CUSTOMER)[1] == 0
    session.close()
    engine.dispose()


def test_idempotency_conflict_and_ticket_lifecycle_versioning():
    engine, session = _repository()
    repo = TicketRepository(session)
    ticket, _ = repo.create({"lane": "EXTERNAL_CUSTOMER", "subject": "Payment", "description": "Synthetic issue"}, idempotency_key="same-key")
    with pytest.raises(TicketConflict):
        repo.create({"lane": "EXTERNAL_CUSTOMER", "subject": "Different", "description": "Synthetic"}, idempotency_key="same-key")
    updated = repo.patch(ticket.id, {"status": "TRIAGED"}, expected_version=1)
    assert updated.status == TicketStatus.TRIAGED.value
    with pytest.raises(InvalidTicketTransition):
        repo.patch(ticket.id, {"status": "OPEN"}, expected_version=2)
    with pytest.raises(TicketConflict):
        repo.patch(ticket.id, {"status": "IN_PROGRESS"}, expected_version=1)
    session.close()
    engine.dispose()


def test_triage_produces_partial_safe_suggestions_for_both_lanes():
    orchestrator = TriageOrchestrator(classifier=None)
    internal = orchestrator.run(TicketInput(SupportLane.INTERNAL_IT, "VPN unavailable", "Several staff cannot connect", 12, "en"), ticket_id="it-1")
    external = orchestrator.run(TicketInput(SupportLane.EXTERNAL_CUSTOMER, "Duplicate payment", "Charged twice for subscription", language_code="en"), ticket_id="customer-1")
    assert internal.category.status.value == "UNCERTAIN"
    assert internal.category.value == "Incident"
    assert internal.category.provider == "acss_internal_taxonomy_rules"
    assert internal.category.provider_version == "0.1.0-dev"
    assert internal.category.release_status == "development_rule_based"
    assert internal.priority.value == "HIGH"
    assert internal.routing.team == "IT_NETWORK"
    assert internal.sentiment.value == "NEUTRAL"
    assert internal.requires_manual_review is True
    assert external.routing.team == "CUSTOMER_BILLING"
    assert external.priority.value == "MEDIUM"
    assert external.sentiment.status.value == "SUCCESS"


def test_triage_redacts_pii_before_policy_and_sentiment_provider():
    class RecordingSentiment:
        name = "synthetic-test-provider"
        version = "fixture-v1"
        supported_languages = ("en",)

        def __init__(self):
            self.seen = ""

        def analyze(self, text: str, language: str | None = None):
            self.seen = text
            return "NEUTRAL", None

    provider = RecordingSentiment()
    secret_marker = "synthetic.person@example.invalid"
    result = TriageOrchestrator(classifier=None, sentiment_provider=provider).run(
        TicketInput(SupportLane.EXTERNAL_CUSTOMER, "Account question", f"Contact {secret_marker}", language_code="en"),
        ticket_id="synthetic-redaction",
    )
    assert secret_marker not in provider.seen
    assert "[EMAIL]" in provider.seen
    assert result.sentiment.value == "NEUTRAL"
    assert result.sentiment.confidence is None


def test_triage_keeps_other_results_when_category_inference_fails():
    class Metadata:
        development_only = False
        dataset_provenance = "approved-external-customer-support"
        model_name = "test-model"
        model_version = "test-version"
        source_run_id = None
        dataset_version = "fixture-v1"
        anonymizer_version = "1.0.0"
        confidence_method = "predict_proba"
        confidence_calibrated = False

    class BrokenClassifier:
        metadata = Metadata()

        def classify(self, _text):
            raise RuntimeError("synthetic inference failure detail")

    result = TriageOrchestrator(
        classifier=BrokenClassifier(),
        category_supported_lanes=(SupportLane.EXTERNAL_CUSTOMER,),
        category_supported_languages=("en",),
    ).run(
        TicketInput(SupportLane.EXTERNAL_CUSTOMER, "Payment", "A synthetic billing request", language_code="en"),
        ticket_id="partial-result",
    )
    assert result.category.status.value == "FAILED"
    assert "synthetic inference failure detail" not in result.category.reason
    assert result.priority.value == "MEDIUM"
    assert result.routing.team == "CUSTOMER_BILLING"
    assert result.requires_manual_review is True


def test_french_development_policies_and_unsupported_arabic():
    result = TriageOrchestrator(classifier=None).run(
        TicketInput(SupportLane.INTERNAL_IT, "Problème de connexion", "Plusieurs employés ne peuvent plus accéder au réseau de l'entreprise", 12, "fr"),
        ticket_id="fr-ticket-fixture",
    )
    assert result.priority.value == "HIGH"
    assert result.priority.policy_version == "0.2.0-dev"
    assert result.routing.team == "IT_NETWORK"
    assert result.routing.status.value == "UNCERTAIN"
    assert result.category.value == "Incident"
    assert result.category.status.value == "UNCERTAIN"
    assert result.sentiment.status.value == "UNAVAILABLE"
    arabic = TriageOrchestrator(classifier=None).run(
        TicketInput(SupportLane.INTERNAL_IT, "synthetic", "synthetic", language_code="ar"),
        ticket_id="ar-fixture",
    )
    assert arabic.priority.status.value == "UNSUPPORTED"
    assert arabic.routing.status.value == "UNSUPPORTED"
    assert arabic.sentiment.value == "UNKNOWN"


@pytest.mark.parametrize(
    ("language", "description", "expected"),
    [
        ("en", "Please grant access to the synthetic dashboard", "Request"),
        ("en", "The same software bug keeps failing repeatedly", "Problem"),
        ("en", "Scheduled deployment for a configuration change", "Change"),
        ("fr", "Demande: besoin d'accès au tableau de bord", "Request"),
        ("fr", "Même problème récurrent avec ce bogue", "Problem"),
        ("fr", "Déploiement planifié après modification de configuration", "Change"),
    ],
)
def test_internal_taxonomy_category_hints_are_explicit_and_reviewable(language, description, expected):
    result = TriageOrchestrator(classifier=None).run(
        TicketInput(SupportLane.INTERNAL_IT, "Synthetic internal ticket", description, language_code=language),
        ticket_id="taxonomy-fixture",
    )
    assert result.category.value == expected
    assert result.category.status.value == "UNCERTAIN"
    assert result.category.provider == "acss_internal_taxonomy_rules"
    assert result.category.release_status == "development_rule_based"
    assert result.requires_manual_review is True
    assert result.category.confidence is None


def test_internal_taxonomy_conflicting_evidence_requires_manual_category():
    result = TriageOrchestrator(classifier=None).run(
        TicketInput(
            SupportLane.INTERNAL_IT,
            "Synthetic request",
            "Please grant access because the service is unavailable",
            language_code="en",
        ),
        ticket_id="taxonomy-conflict-fixture",
    )
    assert result.category.status.value == "UNCERTAIN"
    assert result.category.value is None
    assert result.requires_manual_review is True


def test_external_model_unavailable_is_not_replaced_by_a_dummy_or_rule_category():
    result = TriageOrchestrator(
        classifier=None,
        category_supported_lanes=(SupportLane.EXTERNAL_CUSTOMER,),
        category_supported_languages=("en",),
    ).run(
        TicketInput(SupportLane.EXTERNAL_CUSTOMER, "Synthetic billing ticket", "Synthetic subscription request", language_code="en"),
        ticket_id="unavailable-model-fixture",
    )
    assert result.category.status.value == "UNAVAILABLE"
    assert result.category.value is None
    assert result.category.model_name is None
    assert result.requires_manual_review is True


def test_category_aware_routing_uses_configured_map_and_flags_conflicts():
    ticket = TicketInput(SupportLane.EXTERNAL_CUSTOMER, "Duplicate payment", "A synthetic subscription payment was duplicated", language_code="en")
    category = CategoryRecommendation(status=CapabilityStatus.SUCCESS, value="Request", confidence=0.63, reason="synthetic candidate")
    mapped = RoutingPolicy(category_team_map={(SupportLane.EXTERNAL_CUSTOMER, "Request"): "CUSTOMER_BILLING"})
    result = mapped.recommend(ticket, category)
    assert result.team == "CUSTOMER_BILLING"
    assert "Category-aware" in result.reason
    assert result.manual_review is True
    conflicting = RoutingPolicy(category_team_map={(SupportLane.EXTERNAL_CUSTOMER, "Request"): "CUSTOMER_TECHNICAL_SUPPORT"})
    conflict = conflicting.recommend(ticket, category)
    assert conflict.team is None
    assert conflict.manual_review is True
    assert mapped.fingerprint != conflicting.fingerprint


def test_vader_sentiment_provider_is_local_english_and_does_not_claim_probability():
    from backend.app.services.ticket_triage import VaderSentimentProvider

    provider = VaderSentimentProvider()
    positive = provider.analyze("This fictional support experience is great and helpful", "en")
    negative = provider.analyze("This synthetic service is awful and very disappointing", "en-US")
    neutral = provider.analyze("The synthetic ticket asks about an account setting", "en")
    assert positive == ("POSITIVE", None)
    assert negative == ("NEGATIVE", None)
    assert neutral[0] == "NEUTRAL" and neutral[1] is None
    assert provider.supported_languages == ("en",)
    assert provider.version.startswith("3.3.2:")
    with pytest.raises(ValueError, match="unsupported"):
        provider.analyze("synthetic", "fr")


def test_human_override_preserves_recommendation_and_event_payload_has_no_text():
    engine, session = _repository()
    repo = TicketRepository(session)
    ticket, _ = repo.create({"lane": "INTERNAL_IT", "subject": "private subject", "description": "private body"})
    triage = repo.add_triage(ticket.id, {"priority": {"value": "HIGH"}}, duration_ms=1.25, requires_manual_review=True)
    decision = repo.add_decision(ticket.id, triage_id=triage.id, attribute="priority", action="OVERRIDE", original="HIGH", final="MEDIUM", reason="Agent assessed one user", agent_ref="agent-fixture")
    assert decision.original_recommendation == "HIGH"
    assert decision.final_value == "MEDIUM"
    assert repo.get(ticket.id).approved_priority == "MEDIUM"
    events = list(session.scalars(select(TicketEventRecord)))
    assert all("private subject" not in str(event.metadata_json) and "private body" not in str(event.metadata_json) for event in events)
    assert any(event.event_type == "AgentRecommendationOverridden" for event in events)
    session.close()
    engine.dispose()


def test_ticket_database_bootstrap_is_explicit_and_refuses_partial_schema():
    engine = create_engine("sqlite://")
    with pytest.raises(RuntimeError, match="missing"):
        bootstrap_schema(engine, apply=False)
    assert bootstrap_schema(engine, apply=True) == "created"
    assert bootstrap_schema(engine, apply=True) == "already_present"
    engine.dispose()

    partial = create_engine("sqlite://")
    with partial.begin() as connection:
        connection.exec_driver_sql("CREATE TABLE unrelated_table (id INTEGER)")
    with pytest.raises(RuntimeError, match="unversioned"):
        bootstrap_schema(partial, apply=True)
    partial.dispose()


def test_alembic_migration_is_repeatable_and_preserves_ticket_rows():
    engine = create_engine("sqlite://")
    assert bootstrap_schema(engine, apply=True) == "created"
    now = datetime.now(timezone.utc).isoformat()
    with engine.begin() as connection:
        connection.execute(text("INSERT INTO acss_tickets (id, lane, subject, description, status, version, created_at, updated_at) VALUES ('migration-fixture', 'INTERNAL_IT', 'synthetic subject', 'synthetic body', 'OPEN', 1, :now, :now)"), {"now": now})
    assert bootstrap_schema(engine, apply=True) == "already_present"
    with engine.connect() as connection:
        assert connection.execute(text("SELECT subject FROM acss_tickets WHERE id='migration-fixture'")).scalar_one() == "synthetic subject"
        assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "0005_anomaly_coverage_service"
    engine.dispose()


def test_bootstrap_refuses_existing_unversioned_schema_without_stamping():
    engine = create_engine("sqlite://")
    TicketBase.metadata.create_all(engine)
    with pytest.raises(RuntimeError, match="unversioned"):
        bootstrap_schema(engine, apply=True)
    with engine.connect() as connection:
        assert "alembic_version" not in set(connection.exec_driver_sql("SELECT name FROM sqlite_master WHERE type='table'").scalars())
    engine.dispose()


def test_production_ticket_database_requires_postgresql_without_echoing_url():
    with pytest.raises(RuntimeError, match="URL_FILE") as error:
        ticket_database_url({"ACSS_ENVIRONMENT": "production", "ACSS_TICKETS_DATABASE_URL": "postgresql://private"})
    assert "private" not in str(error.value)


def test_ticket_database_url_can_be_read_from_an_external_secret_file(tmp_path):
    secret_file = tmp_path / "ticket-db-url"
    url = "postgresql+psycopg2://acss_app:synthetic-secret@db/acss_app"
    secret_file.write_text(url, encoding="utf-8")
    result = ticket_database_url({"ACSS_ENVIRONMENT": "production", "ACSS_TICKETS_DATABASE_URL_FILE": str(secret_file)})
    assert result == url


def test_production_database_url_rejects_mlflow_database(tmp_path):
    secret_file = tmp_path / "app-url"
    secret_file.write_text("postgresql+psycopg2://acss_app:fixture@db/mlflow", encoding="utf-8")
    with pytest.raises(RuntimeError, match="dedicated PostgreSQL"):
        ticket_database_url({"ACSS_ENVIRONMENT": "production", "ACSS_TICKETS_DATABASE_URL_FILE": str(secret_file)})


def test_production_migrations_use_a_separate_file_backed_database_identity(tmp_path):
    migration_file = tmp_path / "migration-url"
    migration_url = "postgresql+psycopg2://acss_migrator:fixture@db/acss_tickets"
    migration_file.write_text(migration_url, encoding="utf-8")
    assert ticket_database_url(
        {"ACSS_ENVIRONMENT": "production", "ACSS_TICKETS_MIGRATION_DATABASE_URL_FILE": str(migration_file)},
        purpose="migration",
    ) == migration_url
