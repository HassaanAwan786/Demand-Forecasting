import datetime as dt

import pytest
from fastapi.testclient import TestClient

from demand_forecasting import api
from demand_forecasting.service import ForecastService


@pytest.fixture(scope="module")
def client(daily, tmp_path_factory):
    d = tmp_path_factory.mktemp("svc")
    svc = ForecastService(data_path=str(d / "daily.csv"), model_dir=str(d / "model"))
    svc.set_history(daily)
    svc.train()
    api.service = svc
    api.API_KEY = None
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["model_trained"]


def test_forecast(client):
    r = client.post("/v1/forecast", json={"horizon_days": 7, "cities": ["Karachi"], "vehicle_types": ["Pickup"]})
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 7 and body[0]["city"] == "Karachi"


def test_unknown_city_rejected(client):
    assert client.post("/v1/forecast", json={"cities": ["Atlantis"]}).status_code == 422


def test_fleet_and_quote(client):
    r = client.post("/v1/recommendations/fleet", json={
        "horizon_days": 7, "cities": ["Lahore"], "available_fleet": {"Lahore": {"Pickup": 2}}})
    assert r.status_code == 200 and "surge_schedule" in r.json()
    last = dt.date.fromisoformat(client.get("/health").json()["history_until"])
    q = client.post("/v1/pricing/quote", json={
        "origin_city": "Lahore", "vehicle_type": "Pickup", "pickup_date": str(last + dt.timedelta(days=3)),
        "distance_km": 180, "duration_s": 12000, "fuel_price": 280, "vehicles_available": 2}).json()
    assert 0.9 <= q["surge_multiplier"] <= 1.5
    assert q["suggested_price_pkr"] == round(q["base_price_pkr"] * q["surge_multiplier"])


def test_ingest_extends_history(client):
    last = dt.date.fromisoformat(client.get("/health").json()["history_until"])
    new_day = str(last + dt.timedelta(days=1))
    r = client.post("/v1/bookings", json={"bookings": [
        {"pickup_date": new_day, "origin_city": "Quetta", "vehicle_type": "Large Truck"}] * 3})
    assert r.json() == {"ingested": 3, "history_until": new_day}


def test_api_key_enforced(client):
    api.API_KEY = "secret"
    try:
        assert client.post("/v1/forecast", json={}).status_code == 401
        assert client.post("/v1/forecast", json={"horizon_days": 1}, headers={"X-API-Key": "secret"}).status_code == 200
    finally:
        api.API_KEY = None
