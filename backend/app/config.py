from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ACSS Support Intelligence API"
    database_url: str = "sqlite:///./acss.db"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    knowledge_dir: str = "./data/knowledge"
    model_dir: str = str(Path(__file__).resolve().parents[1] / "models")
    llm_enabled: bool = False
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout_seconds: int = 20
    auth_required: bool = False
    jwt_secret: str = ""
    access_token_expire_seconds: int = 3600
    bootstrap_admin_email: str = ""
    bootstrap_admin_password: str = ""
    mlflow_tracking_uri: str = "http://localhost:5000"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_enabled: bool = True
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "acss_knowledge"
    qdrant_api_key: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_from_email: str = ""
    smtp_starttls: bool = True
    chat_webhook_url: str = ""
    public_app_url: str = "http://localhost:5173"
    sla_critical_hours: int = 4
    sla_high_hours: int = 8
    sla_medium_hours: int = 24
    sla_low_hours: int = 72
    sla_first_response_critical_hours: int = 1
    sla_first_response_high_hours: int = 4
    sla_first_response_medium_hours: int = 8
    sla_first_response_low_hours: int = 24
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
