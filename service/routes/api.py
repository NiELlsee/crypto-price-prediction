"""HTTP-маршруты сервиса."""

from datetime import date
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from service.auth import get_settings, issue_token, require_jwt
from service.config import Settings
from service.database import PredictionRow, get_db
from service.logic import forward
from service.model import ModelArtifact, ModelInputError
from service.repository import delete_history, get_history
from service.schemas import (
    DeletedResponse,
    ErrorResponse,
    ForwardRequest,
    HealthResponse,
    HistoryPage,
    InfoResponse,
    LoginRequest,
    ModelInfo,
    Prediction,
    TokenResponse,
)

router = APIRouter()
Db = Annotated[Session, Depends(get_db)]
Config = Annotated[Settings, Depends(get_settings)]
CurrentUser = Annotated[str, Depends(require_jwt)]
UNAVAILABLE: dict[int | str, dict[str, Any]] = {503: {"model": ErrorResponse}}
UNAUTHORIZED: dict[int | str, dict[str, Any]] = {401: {"model": ErrorResponse}}


def get_model(request: Request) -> ModelArtifact:
    artifact = cast(ModelArtifact | None, request.app.state.model)
    if artifact is None:
        raise HTTPException(503, "Model artifact missing; run python -m service.train")
    return artifact


Model = Annotated[ModelArtifact, Depends(get_model)]


@router.get("/info", response_model=InfoResponse, tags=["Service"])
def info(request: Request) -> InfoResponse:
    return InfoResponse(
        service="SOL forecasting API",
        description="SOLUSDT: one-day log return and seven-day RMS volatility (Random Forest and RidgeLogRatio).",
        model_ready=request.app.state.model is not None,
        warning="Experimental research only. Robust return forecast skill is not established.",
    )


@router.get(
    "/health", response_model=HealthResponse, tags=["Service"],
    responses={503: {"model": HealthResponse}},
)
def health(request: Request, response: Response, db: Db) -> HealthResponse:
    try:
        # Проверяем не только соединение, но и наличие схемы БД.
        db.execute(select(PredictionRow.id).limit(1))
        database_ok = True
    except SQLAlchemyError:
        database_ok = False
    model_ok = request.app.state.model is not None
    ready = database_ok and model_ok
    if not ready:
        response.status_code = 503
    return HealthResponse(
        status="ok" if ready else "not_ready",
        database="ok" if database_ok else "unavailable",
        model="ready" if model_ok else "missing",
    )


@router.get("/models", response_model=ModelInfo, tags=["Service"], responses=UNAVAILABLE)
def models(model: Model) -> ModelInfo:
    return model.info()


@router.post(
    "/forward", response_model=Prediction, status_code=201, tags=["Predictions"],
    responses={400: {"model": ErrorResponse}, **UNAVAILABLE},
    summary="Predict SOL log return (1d) and RMS volatility (7d)",
)
def predict(data: ForwardRequest, db: Db, model: Model) -> Prediction:
    try:
        return forward(db, model, data)
    except ModelInputError as exc:
        raise HTTPException(400, str(exc)) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(503, "Database unavailable") from exc


@router.get(
    "/history", response_model=HistoryPage, tags=["Predictions"],
    responses={400: {"model": ErrorResponse}, **UNAVAILABLE},
)
def history(
    db: Db,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    from_date: date | None = None,
    to_date: date | None = None,
    model_version: Annotated[str | None, Query(max_length=128)] = None,
) -> HistoryPage:
    if from_date is not None and to_date is not None and from_date > to_date:
        raise HTTPException(400, "from_date must be <= to_date")
    try:
        return get_history(db, limit, offset, from_date, to_date, model_version)
    except SQLAlchemyError as exc:
        raise HTTPException(503, "Database unavailable") from exc


@router.get(
    "/history/{prediction_id}", response_model=Prediction, tags=["Predictions"],
    responses={404: {"model": ErrorResponse}, **UNAVAILABLE},
)
def history_item(prediction_id: int, db: Db) -> Prediction:
    try:
        row = db.get(PredictionRow, prediction_id)
    except SQLAlchemyError as exc:
        raise HTTPException(503, "Database unavailable") from exc
    if row is None:
        raise HTTPException(404, "Prediction not found")
    return Prediction.model_validate(row)


@router.post("/token", response_model=TokenResponse, tags=["Auth"], responses=UNAUTHORIZED)
def token(data: LoginRequest, settings: Config) -> TokenResponse:
    return TokenResponse(access_token=issue_token(data, settings))


@router.delete(
    "/history", response_model=DeletedResponse, tags=["Predictions"],
    responses={**UNAUTHORIZED, **UNAVAILABLE},
)
def purge_history(db: Db, _current_user: CurrentUser) -> DeletedResponse:
    try:
        return DeletedResponse(deleted=delete_history(db))
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(503, "Database unavailable") from exc
