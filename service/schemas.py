"""Типизированный контракт API (Pydantic v2)."""

from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

Feature = Annotated[FiniteFloat, Field(ge=-1_000_000, le=1_000_000)]
PositiveRms = Annotated[FiniteFloat, Field(gt=0, le=5)]


class MarketFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    r_lag0: Feature
    r_lag1: Feature
    r_lag2: Feature
    r_lag3: Feature
    r_lag4: Feature
    r_btc_lag0: Feature
    r_btc_lag1: Feature
    r_btc_lag2: Feature
    mom_7: Feature
    mom_30: Feature
    dist_ma50: Feature
    btc_mom_7: Feature
    vol_7: Feature
    vol_30: Feature
    vol_ratio: Feature
    range: Feature
    range_7: Feature
    btc_vol_30: Feature
    volume_z: Feature
    corr_btc_30: Feature
    corr_btc_90: Feature
    beta_btc_90: Feature
    funding: Feature
    funding_7: Feature
    funding_change: Feature
    funding_btc_7: Feature
    basis: Feature
    basis_7: Feature
    next_is_weekend: Literal[0, 1]
    taker_buy_share: Feature | None = None
    taker_buy_share_7: Feature | None = None


class ForwardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    as_of: date = Field(description="Дата последней закрытой дневной свечи UTC.")
    features: MarketFeatures
    past_rms_30: PositiveRms = Field(
        description="RMS дневных лог-доходностей за последние 30 закрытых дней, не std."
    )


class Prediction(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    as_of: date
    model_version: str
    return_1d: FiniteFloat
    volatility_7d: FiniteFloat
    inference_ms: FiniteFloat


class HistoryPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[Prediction]


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=256)


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class DeletedResponse(BaseModel):
    deleted: int


class InfoResponse(BaseModel):
    service: str
    description: str
    symbol: Literal["SOLUSDT"] = "SOLUSDT"
    model_ready: bool
    warning: str


class ModelInfo(BaseModel):
    version: str
    trained_until: date
    feature_names: list[str]
    return_model: str = "RandomForest (1 day, 100 trees, depth=3)"
    volatility_model: str = "RidgeLogRatio (7 days, alpha=10000)"
    return_training_rows: int
    volatility_training_rows: int


class HealthResponse(BaseModel):
    status: Literal["ok", "not_ready"]
    database: Literal["ok", "unavailable"]
    model: Literal["ready", "missing"]


class ErrorResponse(BaseModel):
    detail: str
