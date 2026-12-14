"""Service layer: owns the booking history + trained model (used by API and CLI)."""
from __future__ import annotations

import os
import threading
from typing import Optional

import pandas as pd

from .data.adapters import aggregate_daily, load_csv, DAILY_COLS
from .data.synthetic import generate_bookings
from .config import CITIES, VEHICLE_TYPES
from .models.forecaster import DemandForecaster

DATA_PATH = os.environ.get("DF_DATA_PATH", "data/daily_demand.csv")
MODEL_DIR = os.environ.get("DF_MODEL_DIR", "artifacts/model")


class ForecastService:
    def __init__(self, data_path: str = DATA_PATH, model_dir: str = MODEL_DIR):
        self.data_path, self.model_dir = data_path, model_dir
        self._lock = threading.Lock()
        self.daily: Optional[pd.DataFrame] = None
        self.model: Optional[DemandForecaster] = None

    # ---------------------------------------------------------------- data
    def load(self, bootstrap_synthetic: bool = True) -> None:
        if os.path.exists(self.data_path):
            self.daily = load_csv(self.data_path)
        elif bootstrap_synthetic:
            self.bootstrap_synthetic()
        if os.path.exists(os.path.join(self.model_dir, "model.joblib")):
            self.model = DemandForecaster.load(self.model_dir)

    def bootstrap_synthetic(self, seed: int = 42) -> None:
        bookings, fuel = generate_bookings(seed=seed)
        self.set_history(aggregate_daily(bookings, fuel))

    def set_history(self, daily: pd.DataFrame) -> None:
        # Re-index to a complete date x segment grid so gaps become explicit zero-demand days.
        dates = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
        idx = pd.MultiIndex.from_product([dates, CITIES, VEHICLE_TYPES], names=["date", "city", "vehicle_type"])
        d = daily.set_index(["date", "city", "vehicle_type"])[["demand", "fuel_price"]].reindex(idx)
        d["demand"] = d["demand"].fillna(0).astype(int)
        d["fuel_price"] = d["fuel_price"].ffill().bfill()
        with self._lock:
            self.daily = d.reset_index()[DAILY_COLS]
            os.makedirs(os.path.dirname(self.data_path) or ".", exist_ok=True)
            self.daily.to_csv(self.data_path, index=False)

    def ingest_bookings(self, bookings: pd.DataFrame, fuel_price: Optional[float] = None) -> int:
        """Add new booking records (e.g. yesterday's orders) to the history."""
        new = aggregate_daily(bookings)
        # Unknown fuel price -> NaN, so the last known price is carried forward.
        new["fuel_price"] = float("nan") if fuel_price is None else fuel_price
        with self._lock:
            base = self.daily if self.daily is not None else new.iloc[0:0]
            merged = pd.concat([base, new]).groupby(["date", "city", "vehicle_type"], as_index=False).agg(
                demand=("demand", "sum"), fuel_price=("fuel_price", "last"))
        self.set_history(merged)
        return int(new["demand"].sum())

    # --------------------------------------------------------------- model
    def train(self) -> dict:
        if self.daily is None:
            raise RuntimeError("no booking history loaded")
        model = DemandForecaster().fit(self.daily)
        model.save(self.model_dir)
        self.model = model
        return model.metadata

    def require_model(self) -> DemandForecaster:
        if self.model is None:
            raise RuntimeError("model not trained yet: call POST /v1/train")
        return self.model
