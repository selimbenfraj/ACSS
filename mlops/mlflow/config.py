"""Central configuration for ACSS MLflow clients."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.engine import make_url


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _default_local_store_path() -> Path:
    """Keep local MLflow state outside the Git checkout by default."""
    if os.name == "nt":
        base = Path(os.getenv("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    else:
        base = Path(os.getenv("XDG_DATA_HOME", str(Path.home() / ".local" / "share")))
    return base / "acss" / "mlflow"


@dataclass(frozen=True)
class MlflowConfig:
    tracking_uri: str
    experiment_names: dict[str, str]
    local_store_path: Path

    @property
    def local_artifact_path(self) -> Path:
        return self.local_store_path / "artifacts"

    @classmethod
    def from_env(cls) -> "MlflowConfig":
        """Read client settings from environment without loading local secrets."""
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
        configured_store = os.getenv("ACSS_MLFLOW_LOCAL_STORE", "").strip()
        if not tracking_uri:
            local_store_path = Path(
                configured_store or str(_default_local_store_path())
            ).expanduser().resolve()
            database_path = (local_store_path / "mlflow.db").as_posix()
            tracking_uri = f"sqlite:///{database_path}"
        elif configured_store:
            local_store_path = Path(configured_store).expanduser().resolve()
        elif tracking_uri.startswith("sqlite:"):
            database = make_url(tracking_uri).database
            local_store_path = (
                Path(database).expanduser().resolve().parent
                if database and database != ":memory:"
                else (REPOSITORY_ROOT / ".mlflow").resolve()
            )
        else:
            local_store_path = (REPOSITORY_ROOT / ".mlflow").resolve()

        return cls(
            tracking_uri=tracking_uri,
            local_store_path=local_store_path,
            experiment_names={
                "auto_triage": os.getenv(
                    "MLFLOW_EXPERIMENT_AUTO_TRIAGE", "acss-auto-triage"
                ),
                "rag": os.getenv("MLFLOW_EXPERIMENT_RAG", "acss-rag-drafting"),
                "anomaly": os.getenv(
                    "MLFLOW_EXPERIMENT_ANOMALY", "acss-anomaly-detection"
                ),
            },
        )

    def experiment_name(self, component: str) -> str:
        try:
            return self.experiment_names[component]
        except KeyError as exc:
            valid = ", ".join(sorted(self.experiment_names))
            raise ValueError(f"Unknown component {component!r}; expected one of: {valid}") from exc


def get_config() -> MlflowConfig:
    return MlflowConfig.from_env()
