"""Turn forecasts into decisions: fleet sizing and dynamic-pricing advice."""
from __future__ import annotations

import math
from typing import Dict, Optional

import pandas as pd

from .config import VEHICLES
from .pricing import surge_multiplier

Fleet = Dict[str, Dict[str, int]]  # {city: {vehicle_type: vehicles_available}}


def fleet_plan(forecast: pd.DataFrame, available_fleet: Optional[Fleet] = None) -> pd.DataFrame:
    """Vehicles needed per (city, vehicle type) for the forecast window.

    * ``vehicles_needed_typical`` covers the expected demand on the busiest day.
    * ``vehicles_needed_safe`` covers the P90 demand on the busiest day
      (enough fleet 9 days out of 10).
    """
    f = forecast.copy()
    f["trips"] = f["vehicle_type"].map(lambda v: VEHICLES[v].trips_per_day)
    rows = []
    for (city, vt), g in f.groupby(["city", "vehicle_type"]):
        peak = g.loc[g["p90"].idxmax()]
        need_typ = math.ceil(g["expected"].max() / g["trips"].iloc[0])
        need_safe = math.ceil(peak["p90"] / g["trips"].iloc[0])
        avail = None if available_fleet is None else int(available_fleet.get(city, {}).get(vt, 0))
        rows.append({
            "city": city, "vehicle_type": vt,
            "avg_daily_bookings": round(g["expected"].mean(), 1),
            "peak_date": str(pd.Timestamp(peak["date"]).date()),
            "peak_p90_bookings": round(float(peak["p90"]), 1),
            "vehicles_needed_typical": need_typ,
            "vehicles_needed_safe": need_safe,
            "vehicles_available": avail,
            "shortfall": None if avail is None else max(0, need_safe - avail),
        })
    return pd.DataFrame(rows)


def surge_schedule(forecast: pd.DataFrame, available_fleet: Fleet) -> pd.DataFrame:
    """Daily advisory price multiplier per (city, vehicle type)."""
    f = forecast.copy()
    cap = []
    for city, vt in zip(f["city"], f["vehicle_type"]):
        cap.append(available_fleet.get(city, {}).get(vt, 0) * VEHICLES[vt].trips_per_day)
    f["capacity_bookings"] = cap
    f["surge_multiplier"] = [surge_multiplier(d, c) for d, c in zip(f["expected"], f["capacity_bookings"])]
    return f[["date", "city", "vehicle_type", "expected", "capacity_bookings", "surge_multiplier"]]
