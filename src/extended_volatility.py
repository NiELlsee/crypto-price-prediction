"""Чекпойнт 3: прогноз RMS волатильности SOL, walk-forward."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.model_selection import GridSearchCV
from features import build_dataset, feature_columns
from modeling import MeanModel, time_series_cv, walk_forward
from extended_horizons import candidates, nonoverlap, ROOT, self_test as test_returns

HORIZONS = (7, 14, 30, 90, 180)
BASELINES = ("PastSame", "Past30", "HistoricalMean", "EWMA", "GARCH")
EPS = 1e-12


def rms_targets(r, h):
    past = np.sqrt(r.pow(2).rolling(h).mean())
    return past.shift(-h), past


def variances(x, omega, alpha, beta):
    v0 = max(float(np.mean(x[:30] ** 2)), EPS)
    rest, _ = lfilter([1.], [1., -beta], omega + alpha * x[:-1] ** 2,
                      zi=[beta * v0])
    return np.r_[v0, rest]


def fit_garch(x):
    """Gaussian QMLE, нулевое среднее, alpha+beta < 1."""
    def unpack(z):
        return np.exp(z[0]), z[1]*z[2], z[1]*(1-z[2])

    def loss(z):
        v = variances(x, *unpack(z))
        return float(np.mean(np.log(v) + x*x/v))

    scale = max(float(np.mean(x*x)), EPS)
    bounds = [(np.log(scale)-16, np.log(scale)+5), (.001, .999), (.001, .999)]
    fits = [minimize(loss, [np.log(scale*(1-p)), p, a],
                     bounds=bounds, method="L-BFGS-B")
            for p, a in [(.95, .08), (.8, .2), (.98, .2)]]
    good = [f for f in fits if f.success and np.isfinite(f.fun)]
    if not good:
        raise RuntimeError("GARCH: оптимизация не сошлась")
    return unpack(min(good, key=lambda f: f.fun).x)


def garch_forecasts(r, dates, horizons):
    """Дисперсия обновляется ежедневно, параметры — каждые 30 прогнозов."""
    x = r.dropna() * 100
    out = pd.DataFrame(index=dates, columns=horizons, dtype=float)
    prev = None
    for i, t in enumerate(dates):
        if i % 30 == 0:
            hist = x.loc[:t].to_numpy()
            omega, alpha, beta = fit_garch(hist)
            next_v = omega + alpha*hist[-1]**2 + beta*variances(hist, omega, alpha, beta)[-1]
        else:
            for z in x.loc[(x.index > prev) & (x.index <= t)]:
                next_v = omega + alpha*z*z + beta*next_v
        prev = t
        p = alpha + beta
        v_inf = omega/(1-p)
        for h in horizons:
            avg = v_inf + (next_v-v_inf)*np.mean(p**np.arange(h))
            out.loc[t, h] = np.sqrt(max(avg, EPS))/100
    return out


def evaluate(X, r, h, start, garch):
    target, past = rms_targets(r, h)
    _, scale = rms_targets(r, 30)
    ewma = np.sqrt(r.pow(2).ewm(alpha=.06, adjust=False).mean())
    data = X.join(pd.DataFrame(dict(target=target, past=past, scale=scale, ewma=ewma)))
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data = data[(data.target > 0) & (data.scale > 0)]
    X, y = data[X.columns], data.target
    log_target = np.log(y/data.scale)
    test = y.index[y.index >= start]
    if not len(test):
        raise ValueError(f"h={h}: нет тестовых данных")
    train = X.index <= test[0] - pd.Timedelta(days=h)
    if train.sum()//4 - h < 30:
        raise ValueError(f"h={h}: недостаточно истории для CV")
    date = str(start.date())
    preds = {
        "PastSame": (data.loc[test, "past"], {}),
        "Past30": (data.loc[test, "scale"], {}),
        "HistoricalMean": (walk_forward(MeanModel(), X, y, date, h), {}),
        "EWMA": (data.loc[test, "ewma"], {"lambda": .94}),
        "GARCH": (garch.loc[test, h], {"refit_every": 30}),
    }

    def normalized_mae(est, xx, yy):
        s = data.scale.loc[xx.index].to_numpy()
        return -float(np.mean(np.abs(np.exp(yy.to_numpy())-np.exp(est.predict(xx)))*s))

    def direct_mae(est, xx, yy):
        return -float(np.mean(np.abs(yy.to_numpy()-np.maximum(est.predict(xx), 0))))

    models = candidates()
    models["Ridge"][1]["ridge__alpha"] = [1., 10., 100., 1000., 10000.]
    for name, (est, grid) in models.items():
        for norm in ((False, True) if name == "Ridge" else (True,)):
            yy = log_target if norm else y
            search = GridSearchCV(est, grid, cv=time_series_cv(3, h),
                                  scoring=normalized_mae if norm else direct_mae,
                                  error_score="raise")
            search.fit(X.loc[train], yy.loc[train])
            pred = walk_forward(search.best_estimator_, X, yy, date, h)
            pred = np.exp(pred)*data.scale.loc[pred.index] if norm else pred.clip(lower=0)
            preds[name+("LogRatio" if norm else "Direct")] = (pred, search.best_params_)

    actual = y.loc[test]
    windows = nonoverlap(test, h)
    rows, details = [], []
    for name, (pred, params) in preds.items():
        pred = pred.reindex(test)
        if not np.isfinite(pred).all() or (pred < 0).any():
            raise ValueError(f"h={h}, {name}: некорректный прогноз")
        error = actual-pred
        v = pred.pow(2).clip(lower=EPS)
        rows.append(dict(horizon=h, model=name, n_train_initial=int(train.sum()),
                         n_test=len(test), n_nonoverlap=len(windows),
                         test_first=str(test[0].date()), test_last=str(test[-1].date()),
                         MAE=error.abs().mean(), RMSE=np.sqrt(error.pow(2).mean()),
                         QLIKE=(np.log(v)+actual.pow(2)/v).mean(),
                         MAE_nonoverlap=error.loc[windows].abs().mean(),
                         correlation=actual.corr(pred), mean_actual=actual.mean(),
                         mean_prediction=pred.mean(), params=json.dumps(params)))
        details.append(pd.DataFrame(dict(origin=test, horizon=h, model=name,
                                         actual=actual.to_numpy(), prediction=pred.to_numpy())))
    best = min((row for row in rows if row["model"] in BASELINES), key=lambda row: row["MAE"])
    for row in rows:
        row["best_baseline"] = best["model"]
        row["MAE_skill_best_baseline"] = 1-row["MAE"]/best["MAE"] if best["MAE"] > 0 else np.nan
    return rows, details


def self_test():
    test_returns()
    dates = pd.date_range("2020-01-01", periods=1000, freq="D", tz="UTC")
    r = pd.Series(np.arange(1000)/10000+.001, index=dates)
    for h in HORIZONS:
        y, past = rms_targets(r, h)
        t = 500
        assert np.isclose(y.iloc[t], np.sqrt(np.mean(r.iloc[t+1:t+h+1]**2)))
        assert np.isclose(past.iloc[t], np.sqrt(np.mean(r.iloc[t-h+1:t+1]**2)))
        assert y.tail(h).isna().all()
        assert np.allclose(past.loc[:dates[t]], rms_targets(r.loc[:dates[t]], h)[1], equal_nan=True)
    assert np.allclose(variances(np.array([2., 3., 4.]), 1., .1, .8),
                       [29/3, 1+.4+.8*29/3, 1+.9+.8*(1+.4+.8*29/3)])
    r = pd.Series(np.random.default_rng(42).normal(0, .03, len(dates)), index=dates)
    test = dates[800:835]
    p1 = garch_forecasts(r, test, (7, 30))
    p2 = garch_forecasts(r.loc[:test[-1]], test, (7, 30))
    assert np.isfinite(p1.to_numpy()).all() and (p1 > 0).all().all()
    assert np.allclose(p1, p2)
    print("VOLATILITY SELF-TEST OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT/"data/raw")
    parser.add_argument("--output", type=Path, default=ROOT/"data/processed/volatility")
    parser.add_argument("--end", default="2026-11-02")
    parser.add_argument("--test-start", default="2025-05-01")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    end, start = pd.Timestamp(args.end, tz="UTC"), pd.Timestamp(args.test_start, tz="UTC")
    df = pd.read_csv(args.raw/"sol_futures_1d.csv")
    idx = pd.to_datetime(df.timestamp, format="ISO8601", utc=True)
    close = pd.Series(pd.to_numeric(df.close).to_numpy(), index=idx).sort_index().loc[:end]
    if (close.empty or close.index.has_duplicates or
            not close.index.equals(pd.date_range(close.index[0], close.index[-1], freq="D")) or
            not close.index.equals(close.index.normalize()) or close.index[-1] != end or
            not np.isfinite(close).all() or (close <= 0).any()):
        raise ValueError("Нужны непрерывные дневные свечи SOL UTC до указанной даты")
    r = np.log(close).diff()
    dataset = build_dataset(args.raw).loc[:end]
    X = dataset[feature_columns(dataset)].replace([np.inf, -np.inf], np.nan).dropna()
    dates = X.index[(X.index >= start) & (X.index <= end-pd.Timedelta(days=min(HORIZONS)))]
    if not len(dates):
        raise ValueError("Нет дат теста")
    garch = garch_forecasts(r, dates, HORIZONS)
    rows, details = [], []
    for h in HORIZONS:
        rr, dd = evaluate(X, r, h, start, garch)
        rows.extend(rr)
        details.extend(dd)
        print(pd.DataFrame(rr)[["horizon", "model", "MAE", "RMSE", "MAE_skill_best_baseline",
                                "n_test", "n_nonoverlap"]].to_string(index=False), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output/"metrics.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(args.output/"predictions.csv", index=False)


if __name__ == "__main__":
    main()
