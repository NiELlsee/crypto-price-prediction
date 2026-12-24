"""Бизнес-логика прогноза."""

from time import perf_counter

from sqlalchemy.orm import Session

from service.model import ModelArtifact
from service.repository import save_prediction
from service.schemas import ForwardRequest, Prediction


def forward(db: Session, model: ModelArtifact, request: ForwardRequest) -> Prediction:
    start = perf_counter()
    log_return, volatility = model.predict(request)
    elapsed = (perf_counter() - start) * 1000
    return save_prediction(
        db, request.as_of, model.version, log_return, volatility, elapsed,
    )
