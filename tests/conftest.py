"""Тестовая SQL-база мигрируется Alembic. Модель обучается на синтетическом fixture."""

from collections.abc import Iterator
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from service.config import Settings
from service.main import create_app
from service.model import ModelArtifact
from service.schemas import MarketFeatures
from service.train import fit_forest, fit_linear


@pytest.fixture
def artifact() -> ModelArtifact:
    names = [name for name in MarketFeatures.model_fields if not name.startswith("taker_")]
    x = pd.DataFrame(np.random.default_rng(42).normal(size=(140, len(names))), columns=names)
    y = pd.Series(0.01 * x["r_lag0"] - 0.02 * x["r_lag1"])
    return ModelArtifact(
        version="synthetic-test", trained_until=date(2026, 11, 2), feature_names=names,
        return_regressor=fit_forest(x, y),
        volatility_regressor=fit_linear(x, y, 10000),
    )


@pytest.fixture
def settings(tmp_path: Path, artifact: ModelArtifact) -> Settings:
    model_path = tmp_path / "model.json"
    model_path.write_text(artifact.model_dump_json(), encoding="utf-8")
    config = Settings(
        _env_file=None, database_url=f"sqlite:///{tmp_path / 'test.db'}",
        model_path=model_path, jwt_secret="test-only-secret-" * 3,
        admin_password="test-only-password", admin_username="test-admin",
    )
    alembic = Config("alembic.ini")
    alembic.attributes["database_url"] = config.database_url
    command.upgrade(alembic, "head")
    return config


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def body(artifact: ModelArtifact) -> dict:
    return {
        "as_of": "2026-11-02",
        "past_rms_30": 0.03,
        "features": {name: 0.01 if name != "next_is_weekend" else 0
                     for name in artifact.feature_names},
    }
