"""Feature engineering shared by training and (recursive) inference.

The same definitions are implemented twice, once vectorised over the whole
history (training) and once for "the next day given a history matrix"
(inference). `tests/test_features.py` checks they agree exactly, which
prevents train/serve skew.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .config import CITIES, VEHICLE_TYPES, LAGS, ROLL_WINDOWS
from .pk_calendar import calendar_features, CALENDAR_FEATURES

SEGMENT_FEATURES: List[str] = ["city_code", "vehicle_code"]
EXOG_FEATURES: List[str] = ["fuel_price"]
LAG_FEATURES: List[str] = (
    [f"lag_{l}" for l in LAGS] + [f"roll_mean_{w}" for w in ROLL_WINDOWS] + ["roll_std_7"]
)
FEATURES: List[str] = SEGMENT_FEATURES + CALENDAR_FEATURES + EXOG_FEATURES + LAG_FEATURES
CATEGORICAL_MASK = [f in SEGMENT_FEATURES for f in FEATURES]
WARMUP = max(max(LAGS), max(ROLL_WINDOWS))


def segment_codes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["city_code"] = df["city"].map({c: i for i, c in enumerate(CITIES)})
    df["vehicle_code"] = df["vehicle_type"].map({v: i for i, v in enumerate(VEHICLE_TYPES)})
    return df


def build_training_frame(daily: pd.DataFrame) -> pd.DataFrame:
    """Add all features to a daily demand table (vectorised, leakage-free)."""
    df = segment_codes(daily.sort_values(["city", "vehicle_type", "date"]).reset_index(drop=True))
    g = df.groupby(["city", "vehicle_type"], sort=False)["demand"]
    for l in LAGS:
        df[f"lag_{l}"] = g.shift(l)
    shifted = g.shift(1)
    sg = shifted.groupby([df["city"], df["vehicle_type"]], sort=False)
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = sg.transform(lambda s, w=w: s.rolling(w).mean())
    df["roll_std_7"] = sg.transform(lambda s: s.rolling(7).std())
    cal = calendar_features(df["date"]).reset_index(drop=True)
    df = pd.concat([df, cal], axis=1)
    return df


def next_step_history_features(H: np.ndarray) -> Dict[str, np.ndarray]:
    """Lag/rolling features for the day after the last column of H.

    H: array (n_segments, T) of demand, oldest -> newest.
    """
    out = {f"lag_{l}": H[:, -l] for l in LAGS}
    for w in ROLL_WINDOWS:
        out[f"roll_mean_{w}"] = H[:, -w:].mean(axis=1)
    out["roll_std_7"] = H[:, -7:].std(axis=1, ddof=1)
    return out
