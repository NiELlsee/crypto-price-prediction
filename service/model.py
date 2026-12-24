"""Инференс Random Forest и RidgeLogRatio из безопасного JSON-артефакта."""

from datetime import date
from math import exp, fsum, isfinite
from pathlib import Path
from struct import pack, unpack

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from service.schemas import ForwardRequest, MarketFeatures, ModelInfo


class ModelInputError(ValueError):
    pass


class LinearModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    coefficients: list[FiniteFloat]
    means: list[FiniteFloat]
    scales: list[FiniteFloat]
    intercept: FiniteFloat
    training_rows: int = Field(ge=1)

    @model_validator(mode="after")
    def check_scaler(self) -> "LinearModel":
        if not len(self.means) == len(self.scales) == len(self.coefficients):
            raise ValueError("Invalid scaler length")
        if any(scale <= 0 for scale in self.scales):
            raise ValueError("Scaler must be positive")
        return self

    def predict(self, values: list[float]) -> float:
        return self.intercept + fsum(
            weight * ((value - mean) / scale)
            for weight, value, mean, scale in zip(
                self.coefficients, values, self.means, self.scales, strict=True
            )
        )


class DecisionTree(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    children_left: list[int]
    children_right: list[int]
    features: list[int]
    thresholds: list[FiniteFloat]
    values: list[FiniteFloat]

    @model_validator(mode="after")
    def check_tree(self) -> "DecisionTree":
        size = len(self.values)
        if not size or any(len(array) != size for array in (
            self.children_left, self.children_right, self.features, self.thresholds
        )):
            raise ValueError("Invalid tree arrays")
        for i, (left, right, feature) in enumerate(
            zip(self.children_left, self.children_right, self.features, strict=True)
        ):
            if left == right == -1:
                if feature != -2:
                    raise ValueError("Invalid leaf")
            elif not (i < left < size and i < right < size and left != right and feature >= 0):
                raise ValueError("Invalid tree branch")
        return self

    def predict(self, values: list[float]) -> float:
        node = 0
        while self.children_left[node] != -1:
            if values[self.features[node]] <= self.thresholds[node]:
                node = self.children_left[node]
            else:
                node = self.children_right[node]
        return self.values[node]


class ForestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    trees: list[DecisionTree] = Field(min_length=100, max_length=100)
    training_rows: int = Field(ge=1)

    def predict(self, values: list[float]) -> float:
        # sklearn переводит вход RandomForestRegressor в float32 перед сплитами.
        values32 = [float(unpack("f", pack("f", value))[0]) for value in values]
        return fsum(tree.predict(values32) for tree in self.trees) / len(self.trees)


class ModelArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str
    trained_until: date
    feature_names: list[str]
    return_regressor: ForestModel
    volatility_regressor: LinearModel

    @model_validator(mode="after")
    def check_features(self) -> "ModelArtifact":
        expected = set(MarketFeatures.model_fields) - {
            "taker_buy_share", "taker_buy_share_7"
        }
        optional = {"taker_buy_share", "taker_buy_share_7"}
        names = set(self.feature_names)
        if names not in (expected, expected | optional) or len(names) != len(self.feature_names):
            raise ValueError("Invalid feature list")
        if len(self.volatility_regressor.coefficients) != len(names):
            raise ValueError("Invalid coefficient count")
        for tree in self.return_regressor.trees:
            if any(feature >= len(names) for feature in tree.features):
                raise ValueError("Invalid tree feature index")
        return self

    @classmethod
    def load(cls, path: Path) -> "ModelArtifact":
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def info(self) -> ModelInfo:
        return ModelInfo(
            version=self.version,
            trained_until=self.trained_until,
            feature_names=self.feature_names,
            return_training_rows=self.return_regressor.training_rows,
            volatility_training_rows=self.volatility_regressor.training_rows,
        )

    def predict(self, request: ForwardRequest) -> tuple[float, float]:
        if request.as_of < self.trained_until:
            raise ModelInputError("as_of must be on or after the model training cutoff")
        values = []
        for name in self.feature_names:
            value = getattr(request.features, name)
            if value is None:
                raise ModelInputError(f"Missing required feature: {name}")
            values.append(float(value))
        try:
            log_return = self.return_regressor.predict(values)
            log_ratio = self.volatility_regressor.predict(values)
            volatility = exp(log_ratio) * request.past_rms_30
        except (OverflowError, ValueError) as exc:
            raise ModelInputError("Features outside supported numerical range") from exc
        if not isfinite(log_return) or not isfinite(volatility) or volatility <= 0:
            raise ModelInputError("Prediction outside supported numerical range")
        return log_return, volatility
