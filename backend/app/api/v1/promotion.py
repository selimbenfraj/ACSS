"""Read-only champion promotion status endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.app.api.dependencies import require_monitoring_auth
from backend.app.config import ACSSSettings
from backend.app.schemas.promotion import PromotionStatusResponse
from mlops.mlflow.champion_promotion import ChampionPromotionService


router = APIRouter(dependencies=[Depends(require_monitoring_auth)])


def get_champion_promotion_service(
    request: Request,
) -> ChampionPromotionService | None:
    """Return an injected read-only service; never build a real Registry client."""
    service = getattr(request.app.state, "champion_promotion_service", None)
    return service if isinstance(service, ChampionPromotionService) else None


def _settings(request: Request) -> ACSSSettings:
    configured = getattr(request.app.state, "settings", None)
    return configured if isinstance(configured, ACSSSettings) else ACSSSettings.from_environment()


@router.get("/status", response_model=PromotionStatusResponse)
def status(
    request: Request,
    service: ChampionPromotionService | None = Depends(get_champion_promotion_service),
) -> PromotionStatusResponse:
    """Describe the current champion without reading routes or paths."""
    model_name = _settings(request).model_name or ""
    if service is None or not model_name:
        return PromotionStatusResponse(available=False)
    return PromotionStatusResponse(**service.status(model_name).to_dict())
