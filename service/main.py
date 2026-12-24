"""Точка входа ASGI: uvicorn service.main:create_app --factory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy.orm import sessionmaker

from service.config import Settings
from service.database import make_engine
from service.model import ModelArtifact
from service.routes.api import router


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = settings or Settings()  # type: ignore[call-arg]  # values come from env
        app.state.settings = config
        app.state.model = (
            ModelArtifact.load(config.model_path) if config.model_path.is_file() else None
        )
        engine = make_engine(config.database_url)
        app.state.session_factory = sessionmaker(bind=engine, expire_on_commit=False)
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title="SOL Forecast API",
        version="1.0.0",
        description=(
            "Research service for SOLUSDT futures. POST /forward uses a trained model "
            "and stores predictions. POST /token issues a JWT; enter it in Authorize "
            "to access DELETE /history. Returns and RMS are decimal fractions."
        ),
        lifespan=lifespan,
    )
    app.include_router(router)
    return app
