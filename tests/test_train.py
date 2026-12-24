"""Проверка полного пайплайна обучения на искусственных CSV (не рыночная оценка)."""

from pathlib import Path

import numpy as np
import pandas as pd

from service.model import ModelArtifact
from service.train import train


def test_train_from_csv(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=350, freq="D", tz="UTC")
    sol = 100 * np.exp(np.cumsum(rng.normal(0, .03, len(dates))))
    btc = 40000 * np.exp(np.cumsum(rng.normal(0, .015, len(dates))))
    for name, price in (("sol_futures_1d", sol), ("btc_futures_1d", btc),
                        ("sol_spot_1d", sol * (1 + rng.normal(0, .001, len(dates))))):
        pd.DataFrame({
            "timestamp": dates, "close": price, "high": price * 1.01, "low": price * .99,
            "quote_volume": rng.uniform(1e6, 2e6, len(dates)),
            "taker_buy_quote": np.full(len(dates), 5e5),
        }).to_csv(tmp_path / f"{name}.csv", index=False)
    for name in ("sol_funding", "btc_funding"):
        pd.DataFrame({
            "timestamp": dates, "funding_rate": rng.normal(.0001, .0001, len(dates)),
        }).to_csv(tmp_path / f"{name}.csv", index=False)
    cutoff = dates[-10].date()  # следующие 9 свечей уже в CSV, но не попадут в обучение
    artifact, sample = train(tmp_path, str(cutoff))
    assert artifact.trained_until == cutoff
    assert artifact.return_regressor.training_rows - artifact.volatility_regressor.training_rows == 6
    prediction = artifact.predict(sample)
    assert np.isfinite(prediction).all() and prediction[1] > 0
    exported = tmp_path / "model.json"
    exported.write_text(artifact.model_dump_json(), encoding="utf-8")
    np.testing.assert_allclose(ModelArtifact.load(exported).predict(sample), prediction)
    # Отрезаем последние 9 свечей во всех входных CSV и проверяем,
    # что ни параметры, ни прогноз не зависят от этих будущих данных.
    for path in tmp_path.glob("*.csv"):
        path.write_text("\n".join(path.read_text().splitlines()[:-9]) + "\n")
    earlier_artifact, earlier_sample = train(tmp_path, str(cutoff))
    np.testing.assert_allclose(earlier_artifact.predict(earlier_sample), prediction)
    for a, b in zip(
        artifact.return_regressor.trees, earlier_artifact.return_regressor.trees, strict=True
    ):
        assert a.features == b.features
        np.testing.assert_allclose(a.thresholds, b.thresholds)
        np.testing.assert_allclose(a.values, b.values)
    np.testing.assert_allclose(
        artifact.volatility_regressor.coefficients,
        earlier_artifact.volatility_regressor.coefficients,
    )
