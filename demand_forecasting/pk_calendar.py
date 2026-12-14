"""Pakistan-specific calendar knowledge used as model features.

Islamic holidays follow the lunar calendar; the dates below are the
announced / expected dates in Pakistan and can shift by a day depending on
moon sighting. Update `EID_UL_FITR`, `EID_UL_ADHA` and `ASHURA` each year (or
load them from an admin panel) to keep the forecasts accurate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EID_UL_FITR = pd.to_datetime([
    "2023-04-22", "2024-04-10", "2025-03-31", "2026-03-21", "2027-03-10", "2028-02-27",
])
EID_UL_ADHA = pd.to_datetime([
    "2023-06-29", "2024-06-17", "2025-06-07", "2026-05-27", "2027-05-17", "2028-05-05",
])
ASHURA = pd.to_datetime([
    "2023-07-28", "2024-07-16", "2025-07-06", "2026-06-26", "2027-06-15", "2028-06-04",
])
RAMADAN_DAYS = 29

# Fixed-date national holidays (month, day)
FIXED_HOLIDAYS = [(2, 5), (3, 23), (5, 1), (8, 14), (11, 9), (12, 25)]

_CLIP = 21  # days-to-event features are clipped to +/- this value


def _days_to_nearest(dates: pd.DatetimeIndex, events: pd.DatetimeIndex) -> np.ndarray:
    """Signed days from each date to the nearest event (negative = before)."""
    d = dates.values.astype("datetime64[D]").astype(np.int64)[:, None]
    e = events.values.astype("datetime64[D]").astype(np.int64)[None, :]
    diff = d - e
    idx = np.abs(diff).argmin(axis=1)
    out = diff[np.arange(len(d)), idx].astype(float)
    return np.clip(out, -_CLIP, _CLIP)


def _in_window(dates: pd.DatetimeIndex, start_md, end_md) -> np.ndarray:
    md = dates.month * 100 + dates.day
    s = start_md[0] * 100 + start_md[1]
    e = end_md[0] * 100 + end_md[1]
    if s <= e:
        return ((md >= s) & (md <= e)).astype(int)
    return ((md >= s) | (md <= e)).astype(int)  # wraps year end


def calendar_features(dates) -> pd.DataFrame:
    """Return a feature frame (one row per date) of calendar/event signals."""
    dates = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    fitr = _days_to_nearest(dates, EID_UL_FITR)
    adha = _days_to_nearest(dates, EID_UL_ADHA)
    ashura = _days_to_nearest(dates, ASHURA)

    md = list(zip(dates.month, dates.day))
    fixed = np.array([m in FIXED_HOLIDAYS for m in md], dtype=int)
    eid_holiday = (((fitr >= 0) & (fitr <= 2)) | ((adha >= 0) & (adha <= 2))).astype(int)
    holiday = np.maximum.reduce([fixed, eid_holiday, (np.abs(ashura) <= 1).astype(int)])

    return pd.DataFrame(
        {
            "dow": dates.dayofweek,
            "month": dates.month,
            "day_of_month": dates.day,
            "day_of_year": dates.dayofyear,
            "is_sunday": (dates.dayofweek == 6).astype(int),
            "is_month_end": (dates.day >= 25).astype(int),
            "is_public_holiday": holiday,
            "days_to_eid_fitr": fitr,
            "days_to_eid_adha": adha,
            "is_ramadan": ((fitr >= -RAMADAN_DAYS) & (fitr < 0)).astype(int),
            "wheat_harvest": _in_window(dates, (4, 10), (5, 31)),
            "cotton_season": _in_window(dates, (9, 15), (11, 30)),
            "sugarcane_season": _in_window(dates, (11, 15), (3, 15)),
            "monsoon": _in_window(dates, (7, 15), (8, 31)),
        },
        index=dates,
    )


CALENDAR_FEATURES = list(calendar_features(pd.to_datetime(["2025-01-01"])).columns)
