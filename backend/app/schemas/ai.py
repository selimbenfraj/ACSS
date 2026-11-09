from pydantic import BaseModel, Field


class ClassificationRequest(BaseModel):
    text: str = Field(min_length=5, max_length=20000)


class TaskPrediction(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float] = Field(default_factory=dict)


class TicketClassificationResponse(BaseModel):
    category: str
    team: str
    priority: str
    sentiment: str
    confidence: float = Field(ge=0.0, le=1.0)
    classification_source: str
    model_version: str
    predictions: dict[str, TaskPrediction] = Field(default_factory=dict)
    confidence_semantics: str
