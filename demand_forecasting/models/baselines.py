"""Simple baselines the AI model must beat (used in evaluation)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .forecaster import SEGMENTS


def _history(daily: pd.DataFrame) -> pd.DataFrame:
    return (daily.pivot_table(index=["city", "vehicle_type"], columns="date", values="demand", aggfunc="sum")
            .reindex(pd.MultiIndex.from_tuples(SEGMENTS)).fillna(0.0))


def _frame(pivot: pd.DataFrame, values: np.ndarray, horizon: int) -> pd.DataFrame:
    last = pd.Timestamp(pivot.columns.max())
    rows = []
    for step in range(horizon):
        rows.append(pd.DataFrame({
            "date": last + pd.Timedelta(days=step + 1),
            "city": [c for c, _ in SEGMENTS], "vehicle_type": [v for _, v in SEGMENTS],
            "expected": values[:, step],
        }))
    return pd.concat(rows, ignore_index=True)


def seasonal_naive(daily: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Same weekday last week (the usual manual 'what happened last week' guess)."""
    p = _history(daily)
    last7 = p.values[:, -7:]
    return _frame(p, np.tile(last7, (1, int(np.ceil(horizon / 7))))[:, :horizon], horizon)


def moving_average(daily: pd.DataFrame, horizon: int, window: int = 28) -> pd.DataFrame:
    p = _history(daily)
    m = p.values[:, -window:].mean(axis=1, keepdims=True)
    return _frame(p, np.repeat(m, horizon, axis=1), horizon)
