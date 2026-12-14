"""Pricing: the BackCAPS FYP base formula plus an AI demand-driven multiplier."""
from __future__ import annotations

from .config import VEHICLES, SURGE_MIN, SURGE_MAX, SURGE_SENSITIVITY


def base_price_pkr(vehicle_type: str, distance_km: float, duration_s: float, fuel_price: float) -> int:
    """Exact port of the FYP Flutter price formula.

    price = (distance / km_per_litre) * fuel + idle_l_per_h * hours * fuel
            (+ set-up charge when distance < 25 km)
    """
    v = VEHICLES[vehicle_type]
    price = (distance_km / v.km_per_litre) * fuel_price + v.idle_litre_per_hour * (duration_s / 3600) * fuel_price
    price = int(price)
    if distance_km < 25.0:
        price += v.setup_charge_pkr
    return price


def surge_multiplier(forecast_demand: float, available_capacity: float) -> float:
    """Bounded demand/supply multiplier.

    ratio = forecast bookings / bookings the available fleet can serve.
    multiplier = 1 + sensitivity * (ratio - 1), clipped to [SURGE_MIN, SURGE_MAX].
    Capacity of zero with positive demand yields the maximum multiplier.
    """
    if available_capacity <= 0:
        return SURGE_MAX if forecast_demand > 0 else 1.0
    ratio = forecast_demand / available_capacity
    m = 1.0 + SURGE_SENSITIVITY * (ratio - 1.0)
    return round(min(SURGE_MAX, max(SURGE_MIN, m)), 3)
