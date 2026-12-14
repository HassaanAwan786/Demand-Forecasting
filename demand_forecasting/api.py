"""REST API: the integration surface for the BackCAPS Flutter app, the
ASP.NET MVC web portal and any other booking system.

Run:  uvicorn demand_forecasting.api:app --port 8000
Docs: http://localhost:8000/docs  (interactive Swagger UI)
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import date
from typing import Dict, List, Optional

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from . import __version__
from .config import CITIES, VEHICLE_TYPES, VEHICLES, MAX_HORIZON_DAYS
from .pricing import base_price_pkr, surge_multiplier
from .recommend import fleet_plan, surge_schedule
from .service import ForecastService

API_KEY = os.environ.get("DF_API_KEY")  # set in production; unset = open (local dev)
_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_key(key: Optional[str] = Security(_key_header)) -> None:
    if API_KEY and key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


service = ForecastService()


@asynccontextmanager
async def lifespan(_app):
    service.load(bootstrap_synthetic=os.environ.get("DF_BOOTSTRAP_SYNTHETIC", "1") == "1")
    if service.model is None and service.daily is not None:
        service.train()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="BackCAPS Demand Forecasting API",
    version=__version__,
    description="AI demand forecasting for logistics bookings (city x vehicle type).",
)


# ------------------------------------------------------------------ schemas
class Booking(BaseModel):
    booking_id: Optional[str] = None
    pickup_date: date
    origin_city: str
    destination_city: Optional[str] = None
    vehicle_type: str
    status: Optional[str] = "requested"


class IngestRequest(BaseModel):
    bookings: List[Booking]
    fuel_price: Optional[float] = Field(None, description="PKR/litre on those dates")


class ForecastRequest(BaseModel):
    horizon_days: int = Field(14, ge=1, le=MAX_HORIZON_DAYS)
    cities: Optional[List[str]] = None
    vehicle_types: Optional[List[str]] = None
    fuel_price: Optional[float] = Field(None, description="expected PKR/litre; default = latest")


class ForecastPoint(BaseModel):
    date: date
    city: str
    vehicle_type: str
    expected: float
    p10: float
    p90: float


class FleetRequest(ForecastRequest):
    available_fleet: Optional[Dict[str, Dict[str, int]]] = Field(
        None, json_schema_extra={"example": {"Lahore": {"Pickup": 6, "Mini Truck": 4}}})


class QuoteRequest(BaseModel):
    origin_city: str
    vehicle_type: str
    pickup_date: date
    distance_km: float = Field(..., gt=0)
    duration_s: float = Field(..., gt=0)
    fuel_price: float = Field(..., gt=0)
    vehicles_available: int = Field(..., ge=0, description="free vehicles of this type in origin city")


def _validate(cities, vts):
    bad = [c for c in (cities or []) if c not in CITIES] + [v for v in (vts or []) if v not in VEHICLE_TYPES]
    if bad:
        raise HTTPException(422, f"unknown city/vehicle type: {bad}. cities={CITIES}, vehicle_types={VEHICLE_TYPES}")


def _records(df: pd.DataFrame) -> list:
    df = df.copy()
    if "date" in df:
        df["date"] = pd.to_datetime(df["date"]).dt.date.astype(str)
    return df.where(pd.notna(df), None).to_dict(orient="records")


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    return {"status": "ok", "version": __version__, "model_trained": service.model is not None,
            "history_until": None if service.daily is None else str(service.daily["date"].max().date())}


@app.get("/v1/meta", dependencies=[Depends(require_key)])
def meta():
    return {"cities": CITIES, "vehicle_types": VEHICLE_TYPES, "max_horizon_days": MAX_HORIZON_DAYS,
            "model": service.model.metadata if service.model else None}


@app.post("/v1/bookings", dependencies=[Depends(require_key)])
def ingest(req: IngestRequest):
    """Push new booking requests (call nightly, or on every order create)."""
    rows = pd.DataFrame([b.model_dump() for b in req.bookings])
    _validate(rows["origin_city"].unique().tolist(), rows["vehicle_type"].unique().tolist())
    n = service.ingest_bookings(rows, req.fuel_price)
    return {"ingested": n, "history_until": str(service.daily["date"].max().date())}


@app.post("/v1/train", dependencies=[Depends(require_key)])
def train():
    """Retrain on the full history (schedule nightly or weekly)."""
    return service.train()


@app.post("/v1/forecast", response_model=List[ForecastPoint], dependencies=[Depends(require_key)])
def forecast(req: ForecastRequest):
    _validate(req.cities, req.vehicle_types)
    try:
        model = service.require_model()
        fc = model.forecast(service.daily, req.horizon_days, req.fuel_price, req.cities, req.vehicle_types)
    except (RuntimeError, ValueError) as e:
        raise HTTPException(409, str(e))
    return _records(fc)


@app.post("/v1/recommendations/fleet", dependencies=[Depends(require_key)])
def fleet(req: FleetRequest):
    _validate(req.cities, req.vehicle_types)
    fc = service.require_model().forecast(service.daily, req.horizon_days, req.fuel_price, req.cities, req.vehicle_types)
    out = {"fleet_plan": _records(fleet_plan(fc, req.available_fleet))}
    if req.available_fleet:
        out["surge_schedule"] = _records(surge_schedule(fc, req.available_fleet))
    return out


@app.post("/v1/pricing/quote", dependencies=[Depends(require_key)])
def quote(req: QuoteRequest):
    """FYP base price x AI demand multiplier for one booking."""
    _validate([req.origin_city], [req.vehicle_type])
    model = service.require_model()
    last = service.daily["date"].max().date()
    horizon = (req.pickup_date - last).days
    if not 1 <= horizon <= MAX_HORIZON_DAYS:
        raise HTTPException(422, f"pickup_date must be 1..{MAX_HORIZON_DAYS} days after {last}")
    fc = model.forecast(service.daily, horizon, req.fuel_price, [req.origin_city], [req.vehicle_type])
    row = fc.iloc[-1]
    capacity = req.vehicles_available * VEHICLES[req.vehicle_type].trips_per_day
    mult = surge_multiplier(float(row["expected"]), capacity)
    base = base_price_pkr(req.vehicle_type, req.distance_km, req.duration_s, req.fuel_price)
    return {"base_price_pkr": base, "forecast_bookings": float(row["expected"]),
            "capacity_bookings": capacity, "surge_multiplier": mult,
            "suggested_price_pkr": int(round(base * mult)),
            "note": "advisory; customers can still bargain as in the BackCAPS app"}
