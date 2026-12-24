"""Запись результатов и выборки из БД."""

from datetime import date
from typing import cast

from sqlalchemy import delete, func, select
from sqlalchemy.engine import CursorResult
from sqlalchemy.orm import Session

from service.database import PredictionRow
from service.schemas import HistoryPage, Prediction


def save_prediction(
    db: Session, as_of: date, model_version: str, log_return: float,
    volatility: float, inference_ms: float,
) -> Prediction:
    row = PredictionRow(
        as_of=as_of, model_version=model_version, return_1d=log_return,
        volatility_7d=volatility, inference_ms=inference_ms,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return Prediction.model_validate(row)


def get_history(
    db: Session, limit: int, offset: int,
    from_date: date | None, to_date: date | None, model_version: str | None,
) -> HistoryPage:
    conditions = []
    if from_date is not None:
        conditions.append(PredictionRow.as_of >= from_date)
    if to_date is not None:
        conditions.append(PredictionRow.as_of <= to_date)
    if model_version is not None:
        conditions.append(PredictionRow.model_version == model_version)
    total = db.scalar(select(func.count()).select_from(PredictionRow).where(*conditions)) or 0
    rows = db.scalars(
        select(PredictionRow).where(*conditions)
        .order_by(PredictionRow.id.desc()).offset(offset).limit(limit)
    ).all()
    return HistoryPage(
        total=total, limit=limit, offset=offset,
        items=[Prediction.model_validate(row) for row in rows],
    )


def delete_history(db: Session) -> int:
    result = db.execute(delete(PredictionRow))
    count = cast(CursorResult, result).rowcount
    db.commit()
    return count
