"""ML endpoints: the saved XGBoost forecast and Isolation Forest anomalies (503 model_unavailable until trained)."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from backend.app.errors import ApiError, ok
from backend.app.routes import app_state
from backend.app.schemas.common import ERROR_RESPONSES, OkResponse
from backend.app.services.ml import MLService

router = APIRouter(prefix="/ml", tags=["ml"], responses=ERROR_RESPONSES)


def ml_service(request: Request) -> MLService:
    state = app_state(request)
    if state.ml is None:
        raise ApiError(503, "model_unavailable", state.ml_error or "The ML models are not available")
    return state.ml


Service = Annotated[MLService, Depends(ml_service)]


@router.get("/forecast", response_model=OkResponse,
            summary="Daily net sales forecast after the data cutoff (XGBoost), with history and backtest metrics")
def forecast(service: Service,
             category: Annotated[str | None, Query(max_length=100, description="omit for the business total")] = None,
             horizon: Annotated[int, Query(ge=1, le=7)] = 7,
             history_days: Annotated[int, Query(ge=7, le=181)] = 56):
    return ok(service.forecast(category, horizon, history_days))


@router.get("/anomalies", response_model=OkResponse, summary="Isolation Forest anomalies, filtered and paged")
def anomalies(service: Service,
              start: Annotated[str | None, Query(max_length=10, description="YYYY-MM-DD")] = None,
              end: Annotated[str | None, Query(max_length=10, description="YYYY-MM-DD")] = None,
              entity_type: Annotated[str | None,
                                     Query(max_length=16, description="business, category or product")] = None,
              category: Annotated[str | None, Query(max_length=100)] = None,
              severity: Annotated[str | None, Query(max_length=8, description="high, medium or low")] = None,
              limit: Annotated[int, Query(ge=1, le=500)] = 100,
              offset: Annotated[int, Query(ge=0)] = 0):
    return ok(service.anomalies(start, end, entity_type, category, severity, limit, offset))


@router.get("/anomalies/{anomaly_id}", response_model=OkResponse, summary="One anomaly with its context series")
def anomaly(anomaly_id: str, service: Service):
    return ok(service.anomaly(anomaly_id))
