"""SQLAlchemy ORM и внедрение сессии через FastAPI Depends."""

from collections.abc import Iterator
from datetime import date, datetime, timezone

from fastapi import Request
from sqlalchemy import Date, DateTime, Float, Integer, String, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    pass


class PredictionRow(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    as_of: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    return_1d: Mapped[float] = mapped_column(Float, nullable=False)
    volatility_7d: Mapped[float] = mapped_column(Float, nullable=False)
    inference_ms: Mapped[float] = mapped_column(Float, nullable=False)


def make_engine(url: str) -> Engine:
    kwargs = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=kwargs, pool_pre_ping=True)


def get_db(request: Request) -> Iterator[Session]:
    with request.app.state.session_factory() as session:
        yield session
