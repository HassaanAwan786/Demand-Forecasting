"""The AI core: a global gradient-boosted forecaster with uncertainty bands.

One model learns all (city x vehicle type) series together ("global model"),
so small cities borrow strength from big ones. Three gradient-boosted tree
ensembles are trained on the same features:

* ``mean`` - Poisson loss  -> expected number of bookings (counts >= 0)
* ``p10``  - quantile loss -> pessimistic bound (10th percentile)
* ``p90``  - quantile loss -> optimistic bound (90th percentile)

Multi-day forecasts are produced recursively: the forecast for day t+1 is
fed back as history to forecast day t+2, and so on.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .. import __version__
from ..config import CITIES, VEHICLE_TYPES, QUANTILES, MAX_HORIZON_DAYS, MIN_HISTORY_DAYS
from ..features import (
    FEATURES, CATEGORICAL_MASK, WARMUP, build_training_frame, next_step_history_features,
)
from ..pk_calendar import calendar_features

SEGMENTS = [(c, v) for c in CITIES for v in VEHICLE_TYPES]


class DemandForecaster:
    def __init__(self, max_iter: int = 400, learning_rate: float = 0.05,
                 max_leaf_nodes: int = 31, random_state: int = 0):
        self.params = dict(max_iter=max_iter, learning_rate=learning_rate,
                           max_leaf_nodes=max_leaf_nodes, random_state=random_state)
        self.models: Dict[str, HistGradientBoostingRegressor] = {}
        self.metadata: dict = {}

    # ------------------------------------------------------------------ train
    def _new(self, **loss) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            categorical_features=CATEGORICAL_MASK, l2_regularization=1.0, **self.params, **loss
        )

    def fit(self, daily: pd.DataFrame) -> "DemandForecaster":
        n_days = daily["date"].nunique()
        if n_days < MIN_HISTORY_DAYS:
            raise ValueError(f"need at least {MIN_HISTORY_DAYS} days of history, got {n_days}")
        df = build_training_frame(daily).dropna(subset=[f"lag_{WARMUP}"])
        X, y = df[FEATURES], df["demand"].astype(float)
        lo, hi = QUANTILES
        self.models = {
            "mean": self._new(loss="poisson").fit(X, y),
            "p10": self._new(loss="quantile", quantile=lo).fit(X, y),
            "p90": self._new(loss="quantile", quantile=hi).fit(X, y),
        }
        self.metadata = {
            "module_version": __version__,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "train_start": str(daily["date"].min().date()),
            "train_end": str(daily["date"].max().date()),
            "n_training_rows": int(len(df)),
            "features": FEATURES,
            "quantiles": list(QUANTILES),
            "params": self.params,
        }
        return self

    @property
    def is_fitted(self) -> bool:
        return bool(self.models)

    # --------------------------------------------------------------- predict
    def forecast(self, daily: pd.DataFrame, horizon: int = 14,
                 future_fuel_price: Optional[float] = None,
                 cities: Optional[Sequence[str]] = None,
                 vehicle_types: Optional[Sequence[str]] = None) -> pd.DataFrame:
        """Forecast `horizon` days after the last date in `daily`."""
        if not self.is_fitted:
            raise RuntimeError("model is not trained")
        if not 1 <= horizon <= MAX_HORIZON_DAYS:
            raise ValueError(f"horizon must be 1..{MAX_HORIZON_DAYS}")

        pivot = (daily.pivot_table(index=["city", "vehicle_type"], columns="date",
                                   values="demand", aggfunc="sum")
                 .reindex(pd.MultiIndex.from_tuples(SEGMENTS)).fillna(0.0))
        if pivot.shape[1] < WARMUP:
            raise ValueError(f"need at least {WARMUP} days of recent history to forecast")
        H = pivot.values[:, -WARMUP:].astype(float)
        last_date = pd.Timestamp(pivot.columns.max())
        fuel = future_fuel_price
        if fuel is None:
            fuel = float(daily.loc[daily["date"] == last_date, "fuel_price"].mean())

        city_code = np.array([CITIES.index(c) for c, _ in SEGMENTS])
        veh_code = np.array([VEHICLE_TYPES.index(v) for _, v in SEGMENTS])
        out: List[pd.DataFrame] = []
        for step in range(1, horizon + 1):
            date = last_date + pd.Timedelta(days=step)
            cal = calendar_features([date]).iloc[0]
            feats = {"city_code": city_code, "vehicle_code": veh_code, "fuel_price": np.full(len(SEGMENTS), fuel)}
            feats.update({k: np.full(len(SEGMENTS), v) for k, v in cal.items()})
            feats.update(next_step_history_features(H))
            X = pd.DataFrame(feats)[FEATURES]
            mean = np.clip(self.models["mean"].predict(X), 0, None)
            p10 = np.clip(self.models["p10"].predict(X), 0, None)
            p90 = np.clip(self.models["p90"].predict(X), 0, None)
            p10, p90 = np.minimum(p10, mean), np.maximum(p90, mean)
            H = np.hstack([H[:, 1:], mean[:, None]])
            out.append(pd.DataFrame({
                "date": date, "city": [c for c, _ in SEGMENTS], "vehicle_type": [v for _, v in SEGMENTS],
                "expected": mean.round(2), "p10": p10.round(2), "p90": p90.round(2),
            }))
        res = pd.concat(out, ignore_index=True)
        if cities:
            res = res[res["city"].isin(cities)]
        if vehicle_types:
            res = res[res["vehicle_type"].isin(vehicle_types)]
        return res.reset_index(drop=True)

    def feature_importance(self, daily: pd.DataFrame, n_repeats: int = 3, sample: int = 4000) -> pd.Series:
        """Permutation importance of the mean model on recent data (explainability)."""
        from sklearn.inspection import permutation_importance
        df = build_training_frame(daily).dropna(subset=[f"lag_{WARMUP}"]).tail(sample)
        r = permutation_importance(self.models["mean"], df[FEATURES], df["demand"],
                                   n_repeats=n_repeats, random_state=0, scoring="neg_mean_absolute_error")
        return pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False)

    # ------------------------------------------------------------ persistence
    def save(self, model_dir: str) -> str:
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump({"models": self.models, "params": self.params}, os.path.join(model_dir, "model.joblib"))
        with open(os.path.join(model_dir, "metadata.json"), "w") as f:
            json.dump(self.metadata, f, indent=2)
        return model_dir

    @classmethod
    def load(cls, model_dir: str) -> "DemandForecaster":
        blob = joblib.load(os.path.join(model_dir, "model.joblib"))
        obj = cls(**blob["params"])
        obj.models = blob["models"]
        with open(os.path.join(model_dir, "metadata.json")) as f:
            obj.metadata = json.load(f)
        return obj
