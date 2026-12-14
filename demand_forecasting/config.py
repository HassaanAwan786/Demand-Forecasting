"""Domain configuration for the BackCAPS Logistics demand-forecasting module.

Vehicle parameters are taken directly from the BackCAPS FYP pricing logic
(Flutter `buildVehicleBox` price calculation): fuel mileage, idle fuel
consumption and the short-distance set-up charge.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class VehicleSpec:
    name: str
    km_per_litre: float          # FYP: "1 divide by max millage"
    idle_litre_per_hour: float   # FYP: idle consumption
    setup_charge_pkr: int        # FYP: added when distance < 25 km
    trips_per_day: float         # planning assumption used for fleet sizing


VEHICLES: Dict[str, VehicleSpec] = {
    "Pickup": VehicleSpec("Pickup", 13, 2.54, 2000, 3.0),
    "Mini Truck": VehicleSpec("Mini Truck", 10, 3.066, 4000, 2.5),
    "2-Axle Truck": VehicleSpec("2-Axle Truck", 8, 3.79, 6000, 1.5),
    "Large Truck": VehicleSpec("Large Truck", 5, 5.68, 8000, 1.0),
}
VEHICLE_TYPES: List[str] = list(VEHICLES)

# Origin cities served by the platform.
CITIES: List[str] = [
    "Karachi", "Lahore", "Islamabad", "Rawalpindi",
    "Faisalabad", "Multan", "Peshawar", "Quetta",
]

# Cities whose freight is dominated by agriculture (harvest-season effects).
AGRI_CITIES = {"Multan", "Faisalabad", "Lahore"}

# Approximate road distances (km) between cities, used by the synthetic
# generator and the pricing example.
_ROAD_KM = {
    ("Karachi", "Lahore"): 1210, ("Karachi", "Islamabad"): 1410,
    ("Karachi", "Rawalpindi"): 1400, ("Karachi", "Faisalabad"): 1090,
    ("Karachi", "Multan"): 880, ("Karachi", "Peshawar"): 1530,
    ("Karachi", "Quetta"): 690, ("Lahore", "Islamabad"): 375,
    ("Lahore", "Rawalpindi"): 370, ("Lahore", "Faisalabad"): 180,
    ("Lahore", "Multan"): 340, ("Lahore", "Peshawar"): 510,
    ("Lahore", "Quetta"): 1050, ("Islamabad", "Rawalpindi"): 20,
    ("Islamabad", "Faisalabad"): 310, ("Islamabad", "Multan"): 540,
    ("Islamabad", "Peshawar"): 185, ("Islamabad", "Quetta"): 1200,
    ("Rawalpindi", "Faisalabad"): 300, ("Rawalpindi", "Multan"): 530,
    ("Rawalpindi", "Peshawar"): 175, ("Rawalpindi", "Quetta"): 1190,
    ("Faisalabad", "Multan"): 240, ("Faisalabad", "Peshawar"): 480,
    ("Faisalabad", "Quetta"): 860, ("Multan", "Peshawar"): 700,
    ("Multan", "Quetta"): 620, ("Peshawar", "Quetta"): 1180,
}


def road_km(a: str, b: str) -> float:
    if a == b:
        return 25.0
    return float(_ROAD_KM.get((a, b)) or _ROAD_KM[(b, a)])


DEFAULT_FUEL_PRICE_PKR = 280.0

# Forecasting defaults
QUANTILES = (0.1, 0.9)
MAX_HORIZON_DAYS = 90
LAGS = (1, 7, 14, 28)
ROLL_WINDOWS = (7, 28)
MIN_HISTORY_DAYS = 56

# Surge pricing guard-rails (advisory; the platform keeps final control)
SURGE_MIN = 0.90
SURGE_MAX = 1.50
SURGE_SENSITIVITY = 0.5
