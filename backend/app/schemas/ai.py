"""Pydantic schemas for the AI inference API."""

from pydantic import BaseModel, ConfigDict, Field

from backend.app.services.classification_service import MAX_TEXT_CHARS


class ClassificationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(max_length=MAX_TEXT_CHARS)


class ClassificationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    model_name: str
    model_version: str


class ClassificationErrorResponse(BaseModel):
    """Stable, privacy-safe error envelope for the classification endpoint."""

    detail: str
