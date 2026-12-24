"""Обучение двух моделей на исходных CSV третьего чекпойнта.

python -m service.train --raw data/raw --end 2026-11-02
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from service.config import ROOT
from service.model import DecisionTree, ForestModel, LinearModel, ModelArtifact
from service.schemas import ForwardRequest
from src.features import build_dataset, feature_columns


def fit_linear(x: pd.DataFrame, y: pd.Series, alpha: float) -> LinearModel:
    if len(x) < 100:
        raise ValueError("At least 100 complete training observations required")
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    pipe.fit(x, y)
    scaler, ridge = pipe.named_steps["standardscaler"], pipe.named_steps["ridge"]
    model = LinearModel(
        coefficients=ridge.coef_.tolist(), intercept=float(ridge.intercept_),
        means=scaler.mean_.tolist(), scales=scaler.scale_.tolist(),
        training_rows=len(x),
    )
    # Проверяем, что экспортированные коэффициенты дают тот же результат,
    # что и обученный sklearn Pipeline (без pickle и зависимости от его версии).
    np.testing.assert_allclose(
        pipe.predict(x.tail(10)),
        [model.predict(row.tolist()) for row in x.tail(10).to_numpy()],
        rtol=1e-10, atol=1e-12,
    )
    return model


def fit_forest(x: pd.DataFrame, y: pd.Series) -> ForestModel:
    if len(x) < 100:
        raise ValueError("At least 100 complete training observations required")
    # Те же гиперпараметры, что у лучшего Random Forest на 1 дне
    # в расширенном эксперименте чекпойнта 3.
    forest = RandomForestRegressor(
        n_estimators=100, max_depth=3, min_samples_leaf=10, random_state=42, n_jobs=1,
    )
    forest.fit(x, y)
    trees = [
        DecisionTree(
            children_left=tree.tree_.children_left.tolist(),
            children_right=tree.tree_.children_right.tolist(),
            features=tree.tree_.feature.tolist(),
            thresholds=tree.tree_.threshold.tolist(),
            values=tree.tree_.value[:, 0, 0].tolist(),
        )
        for tree in forest.estimators_
    ]
    model = ForestModel(trees=trees, training_rows=len(x))
    # Сравниваем sklearn с экспортированными деревьями на всей обучающей выборке.
    np.testing.assert_allclose(
        forest.predict(x),
        [model.predict(row.tolist()) for row in x.to_numpy()],
        rtol=1e-10, atol=1e-12,
    )
    return model


def train(raw: Path, end: str) -> tuple[ModelArtifact, ForwardRequest]:
    cutoff = pd.Timestamp(end, tz="UTC")
    if cutoff != cutoff.normalize():
        raise ValueError("Cutoff must be a UTC calendar date")
    df = pd.read_csv(raw / "sol_futures_1d.csv")
    dates = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    close = pd.Series(pd.to_numeric(df["close"]).to_numpy(), index=dates).sort_index().loc[:cutoff]
    if (close.empty or close.index.has_duplicates or close.index[-1] != cutoff
            or not close.index.equals(pd.date_range(close.index[0], cutoff, freq="D"))
            or not close.index.equals(close.index.normalize())
            or not np.isfinite(close).all() or (close <= 0).any()):
        raise ValueError("Expected uninterrupted positive daily SOL closes through cutoff")

    dataset = build_dataset(raw).loc[:cutoff]
    names = feature_columns(dataset)
    features = dataset[names].replace([np.inf, -np.inf], np.nan)
    r = np.log(close).diff()
    scale = np.sqrt(r.pow(2).rolling(30).mean())
    future_rms = np.sqrt(r.pow(2).rolling(7).mean()).shift(-7)
    target_return = r.shift(-1)
    target_vol = np.log(future_rms.where(future_rms > 0) / scale.where(scale > 0))

    # Цели считаются только на свечах до cutoff: последние 1/7 дней не
    # используются для обучения соответствующей модели.
    def target_table(target: pd.Series, horizon: int) -> pd.DataFrame:
        table = (
            features.join(target.rename("target"))
            .loc[:cutoff - pd.Timedelta(days=horizon)]
            .replace([np.inf, -np.inf], np.nan).dropna()
        )
        return table

    return_table = target_table(target_return, 1)
    volatility_table = target_table(target_vol, 7)
    return_regressor = fit_forest(return_table[names], return_table["target"])
    volatility_regressor = fit_linear(
        volatility_table[names], volatility_table["target"], 10000.0,
    )
    # Отпечаток параметров обучения позволяет отличать версии при повторном fit.
    fingerprint = hashlib.sha256(
        (return_regressor.model_dump_json() + volatility_regressor.model_dump_json()
         + ",".join(names)).encode()
    ).hexdigest()[:12]
    artifact = ModelArtifact(
        version=f"rf-ridge-{cutoff.date()}-{fingerprint}",
        trained_until=cutoff.date(), feature_names=names,
        return_regressor=return_regressor,
        volatility_regressor=volatility_regressor,
    )
    if cutoff not in features.index or features.loc[cutoff].isna().any():
        raise ValueError("Last candle has incomplete features; check input CSVs")
    sample = ForwardRequest.model_validate({
        "as_of": str(cutoff.date()),
        "features": features.loc[cutoff].to_dict(),
        "past_rms_30": float(scale.loc[cutoff]),
    })
    artifact.predict(sample)
    return artifact, sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--end", default="2026-11-02")
    parser.add_argument("--output", type=Path, default=ROOT / "models/service_model.json")
    parser.add_argument("--example", type=Path, default=ROOT / "examples/forward.json")
    args = parser.parse_args()
    artifact, sample = train(args.raw, args.end)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.example.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(artifact.model_dump_json(indent=2) + "\n", encoding="utf-8")
    args.example.write_text(sample.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"Trained model: {artifact.version}")
    print(f"Training rows: return={artifact.return_regressor.training_rows}, "
          f"volatility={artifact.volatility_regressor.training_rows}")
    print(f"Saved {args.output} and {args.example}")


if __name__ == "__main__":
    main()
