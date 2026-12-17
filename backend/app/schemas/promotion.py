"""Read-only champion promotion status contract.

The response contains no filesystem paths, credentials, ticket payloads, or
internal MLflow URIs. It is intentionally status-only: promotions and rollbacks
require explicit out-of-band authorization and are not exposed as write routes.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PromotionStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    available: bool
    model_name: str | None = None
    champion_version: str | None = None
    promotion_timestamp: str | None = None
    acceptance_report_reference: str | None = None
    artifact_integrity: str = Field(default="UNKNOWN", pattern="^[A-Z_]+$")
    previous_champion: str | None = None
    rollback_available: bool = False
