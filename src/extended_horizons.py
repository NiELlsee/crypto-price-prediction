"""Чекпойнт 3: расширение прогнозов лог-доходности до 30 и 180 дней.
Запуск: python src/extended_horizons.py
"""
from pathlib import Path
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller, kpss

from features import build_dataset, feature_columns
from modeling import MeanModel, time_series_cv, walk_forward

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (1, 3, 7, 30, 180)


def targets(close, h):
    logp = np.log(close)
    return logp.shift(-h) - logp, logp - logp.shift(h)


def nonoverlap(index, h):
    selected = []
    for t in index:
        if not selected or t >= selected[-1] + pd.Timedelta(days=h):
            selected.append(t)
    return pd.DatetimeIndex(selected)


def candidates():
    return {
        "Ridge": (make_pipeline(StandardScaler(), Ridge()),
                  {"ridge__alpha": [1., 10., 100.]}),
        "RandomForest": (RandomForestRegressor(n_estimators=100, random_state=42,
                                              min_samples_leaf=10, n_jobs=1),
                         {"max_depth": [3, 6]}),
        "GradientBoosting": (GradientBoostingRegressor(n_estimators=60, random_state=42,
                                                        min_samples_leaf=10),
                             {"max_depth": [1, 2]}),
    }


def evaluate(features, close, h, start):
    target, past = targets(close, h)
    data = features.join(target.rename("target")).join(past.rename("past"))
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    X, y = data[features.columns], data["target"]
    test = y.index[y.index >= start]
    if len(test) == 0:
        raise ValueError(f"h={h}: нет тестовых данных")
    train = X.index <= test[0] - pd.Timedelta(days=h)
    cv = time_series_cv(3, h)
    if train.sum() // 4 - h < 30:
        raise ValueError(f"h={h}: недостаточно истории для CV")
    date = str(start.date())
    predictions = {
        "Zero": (pd.Series(0., index=test), {}),
        "HistoricalMean": (walk_forward(MeanModel(), X, y, date, h), {}),
        "Persistence": (data.loc[test, "past"], {}),
    }
    for name, (model, grid) in candidates().items():
        search = GridSearchCV(model, grid, cv=cv,
                              scoring="neg_mean_absolute_error", error_score="raise")
        search.fit(X.loc[train], y.loc[train])
        predictions[name] = (walk_forward(search.best_estimator_, X, y, date, h),
                             search.best_params_)
    actual = y.loc[test]
    rows, details = [], []
    for name, (pred, params) in predictions.items():
        pred = pred.reindex(test)
        if not np.isfinite(pred).all():
            raise ValueError(f"h={h}, {name}: некорректный прогноз")
        error = actual - pred
        nz = pred != 0
        denominator = (actual ** 2).mean()
        rows.append({
            "horizon": h, "model": name, "n_train_initial": int(train.sum()),
            "n_test": len(test), "n_nonoverlap": len(nonoverlap(test, h)),
            "test_first": str(test[0].date()), "test_last": str(test[-1].date()),
            "MAE": error.abs().mean(), "RMSE": np.sqrt((error ** 2).mean()),
            "R2_OOS_zero": 1 - (error ** 2).mean() / denominator if denominator > 0 else np.nan,
            "directional_accuracy": (np.sign(actual[nz]) == np.sign(pred[nz])).mean()
                                    if nz.any() else np.nan,
            "n_directional": int(nz.sum()), "params": json.dumps(params),
        })
        details.append(pd.DataFrame({"origin": test, "horizon": h, "model": name,
                                     "actual": actual.to_numpy(), "prediction": pred.to_numpy()}))
    baseline = min(r["MAE"] for r in rows if r["model"] in
                   ("Zero", "HistoricalMean", "Persistence"))
    for row in rows:
        row["MAE_skill_best_baseline"] = 1 - row["MAE"] / baseline if baseline > 0 else np.nan
    return rows, details


def self_test():
    dates = pd.date_range("2020-01-01", periods=1000, freq="D", tz="UTC")
    close = pd.Series(np.exp(np.arange(1000) * .001), index=dates)
    for h in HORIZONS:
        y, past = targets(close, h)
        assert np.allclose(y.dropna(), .001 * h)
        assert np.allclose(past.dropna(), .001 * h)
        assert y.tail(h).isna().all()
        assert len(nonoverlap(y.dropna().index, h)) == (1000-h-1)//h+1
        X = pd.DataFrame({"x": np.arange(1000)}, index=dates)
        changing_y = pd.Series(np.arange(1000, dtype=float), index=dates)
        changing_y.iloc[-h:] = np.nan
        p = walk_forward(MeanModel(), X, changing_y, "2022-01-01", h)
        for t in p.index[::30]:
            expected = changing_y.loc[:t-pd.Timedelta(days=h)].mean()
            assert np.isclose(p.loc[t], expected)
    print("SELF-TEST OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/extended")
    parser.add_argument("--end", default="2026-11-02")
    parser.add_argument("--test-start", default="2025-05-01")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    end, start = pd.Timestamp(args.end, tz="UTC"), pd.Timestamp(args.test_start, tz="UTC")
    df = pd.read_csv(args.raw / "sol_futures_1d.csv")
    dates = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    close = pd.Series(pd.to_numeric(df["close"]).to_numpy(), index=dates).sort_index().loc[:end]
    if (close.empty or close.index.has_duplicates or
            not close.index.equals(pd.date_range(close.index[0], close.index[-1], freq="D")) or
            not close.index.equals(close.index.normalize())):
        raise ValueError("Нужны непрерывные дневные свечи SOL UTC")
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Цены должны быть положительными и конечными")
    if close.index[-1] != end:
        raise ValueError("История не покрывает указанную конечную дату")
    dataset = build_dataset(args.raw).loc[:end]
    X = dataset[feature_columns(dataset)]
    rows, predictions, diagnostics = [], [], []
    for h in HORIZONS:
        y, _ = targets(close, h)
        # Описательная статистика до и после начала теста.
        # Для train исключаем таргеты, ещё не известные на начало теста.
        samples = {
            "all": y.dropna(),
            "train": y.loc[y.index <= start - pd.Timedelta(days=h)].dropna(),
            "test": y.loc[y.index >= start].dropna(),
        }
        for period, valid in samples.items():
            windows = valid.loc[nonoverlap(valid.index, h)]
            adf_p, kpss_p = np.nan, np.nan
            # 50 — эвристический порог для отказа от тестов при малой выборке,
            # а не гарантия достаточной мощности.
            if len(windows) >= 50 and windows.std() > 0:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    adf_p = adfuller(windows, autolag="AIC")[1]
                    kpss_p = kpss(windows, regression="c", nlags="auto")[1]
            diagnostics.append({"horizon": h, "period": period, "n": len(valid),
                                "n_nonoverlap": len(windows),
                                "mean": valid.mean(), "std": valid.std(),
                                "lag1_autocorr": valid.autocorr(),
                                "ADF_p_nonoverlap": adf_p, "KPSS_p_nonoverlap": kpss_p})
        results, details = evaluate(X, close, h, start)
        rows.extend(results)
        predictions.extend(details)
        print(pd.DataFrame(results)[["horizon", "model", "MAE", "RMSE", "R2_OOS_zero",
                                     "MAE_skill_best_baseline", "n_test", "n_nonoverlap"]].to_string(index=False))
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(args.output / "predictions.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(args.output / "target_diagnostics.csv", index=False)


if __name__ == "__main__":
    main()
