from sqlalchemy import create_engine, inspect, text
from backend.app.database.migrations import ensure_ticket_classifier_columns


def test_ticket_classifier_columns_migrate_idempotently():
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE tickets (id INTEGER PRIMARY KEY, title VARCHAR(240))"))
    ensure_ticket_classifier_columns(engine)
    ensure_ticket_classifier_columns(engine)
    names = {column["name"] for column in inspect(engine).get_columns("tickets")}
    assert {"classification_source", "ai_model_version", "ai_generation_source", "ai_citations_json", "first_response_at", "first_response_due_at", "resolved_at", "sla_due_at", "survey_token"}.issubset(names)
    engine.dispose()
