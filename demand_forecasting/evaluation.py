"""Rolling-origin backtesting: train only on the past, test on the next days.

This mimics real use: at each cut-off the model knows nothing after that
date, forecasts the next `horizon` days, and is scored against what actually
happened. The AI model is compared with two baselines on the same windows.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .models.forecaster import DemandForecaster
from .models.baselines import seasonal_naive, moving_average


def _metrics(y: np.ndarray, yhat: np.ndarray) -> Dict[str, float]:
    err = yhat - y
    return {
        "WAPE_%": round(100 * np.abs(err).sum() / max(y.sum(), 1e-9), 2),
        "MAE": round(float(np.abs(err).mean()), 3),
        "RMSE": round(float(np.sqrt((err ** 2).mean())), 3),
        "bias_%": round(100 * err.sum() / max(y.sum(), 1e-9), 2),
    }


def backtest(daily: pd.DataFrame, folds: int = 4, horizon: int = 14, **model_kwargs) -> dict:
    last = daily["date"].max()
    keys = ["date", "city", "vehicle_type"]
    per_fold, all_rows = [], []
    for i in range(folds, 0, -1):
        cutoff = last - pd.Timedelta(days=i * horizon)
        train = daily[daily["date"] <= cutoff]
        test = daily[(daily["date"] > cutoff) & (daily["date"] <= cutoff + pd.Timedelta(days=horizon))]
        model = DemandForecaster(**model_kwargs).fit(train)
        ai = model.forecast(train, horizon)
        sn = seasonal_naive(train, horizon).rename(columns={"expected": "seasonal_naive"})
        ma = moving_average(train, horizon).rename(columns={"expected": "moving_avg_28"})
        m = test[keys + ["demand"]].merge(ai, on=keys).merge(sn, on=keys).merge(ma, on=keys)
        m["fold_cutoff"] = cutoff.date()
        all_rows.append(m)
        per_fold.append({"cutoff": str(cutoff.date()), **{f"AI_{k}": v for k, v in _metrics(m["demand"].values, m["expected"].values).items()}})

    res = pd.concat(all_rows, ignore_index=True)
    y = res["demand"].values
    summary = {
        "AI model (gradient boosting)": _metrics(y, res["expected"].values),
        "Seasonal naive (last week)": _metrics(y, res["seasonal_naive"].values),
        "Moving average (28 days)": _metrics(y, res["moving_avg_28"].values),
    }
    coverage = float(((res["p10"] <= y) & (y <= res["p90"])).mean())
    # City-level (all vehicle types summed): what an operations manager plans with
    city = res.groupby(["date", "city"])[["demand", "expected", "seasonal_naive"]].sum()
    summary_city = {
        "AI model": _metrics(city["demand"].values, city["expected"].values),
        "Seasonal naive": _metrics(city["demand"].values, city["seasonal_naive"].values),
    }
    ai_w = summary["AI model (gradient boosting)"]["WAPE_%"]
    sn_w = summary["Seasonal naive (last week)"]["WAPE_%"]
    return {
        "folds": folds, "horizon_days": horizon, "n_points": int(len(res)),
        "segment_level": summary, "city_level": summary_city,
        "p10_p90_interval_coverage_%": round(100 * coverage, 1),
        "error_reduction_vs_seasonal_naive_%": round(100 * (sn_w - ai_w) / sn_w, 1),
        "per_fold": per_fold,
        "_predictions": res,
    }
