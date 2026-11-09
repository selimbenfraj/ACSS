"""Small idempotent schema extensions for existing local ACSS databases."""
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine


def ensure_ticket_classifier_columns(engine: Engine) -> None:
    inspector = inspect(engine)
    if "tickets" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("tickets")}
    datetime_type = "TIMESTAMP WITH TIME ZONE" if engine.dialect.name == "postgresql" else "DATETIME"
    additions = {
        "classification_source": "VARCHAR(60) NOT NULL DEFAULT 'rules_fallback'",
        "ai_model_version": "VARCHAR(80) NOT NULL DEFAULT 'none'",
        "ai_generation_source": "VARCHAR(80) NOT NULL DEFAULT 'human_review_required'",
        "ai_citations_json": "TEXT NOT NULL DEFAULT '[]'",
        "first_response_at": f"{datetime_type} NULL",
        "resolved_at": f"{datetime_type} NULL",
        "first_response_due_at": f"{datetime_type} NULL",
        "sla_due_at": f"{datetime_type} NULL",
        "survey_token": "VARCHAR(64) NOT NULL DEFAULT ''",
    }
    with engine.begin() as connection:
        for name, definition in additions.items():
            if name not in columns:
                connection.execute(text(f"ALTER TABLE tickets ADD COLUMN {name} {definition}"))
