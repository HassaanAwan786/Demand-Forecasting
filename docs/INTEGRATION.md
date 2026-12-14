# Integration Guide

The module runs as a standalone REST service. Any booking system can use it. This guide shows the three BackCAPS touch-points.

## 1. Run the service

```bash
docker build -t demand-forecasting .
docker run -p 8000:8000 -e DF_API_KEY=change-me demand-forecasting
# Swagger UI: http://localhost:8000/docs
```

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `DF_API_KEY` | unset (open) | Required `X-API-Key` header value for `/v1/*` |
| `DF_DATA_PATH` | `data/daily_demand.csv` | Booking history store |
| `DF_MODEL_DIR` | `artifacts/model` | Trained model location |
| `DF_BOOTSTRAP_SYNTHETIC` | `1` | With no data, start from synthetic history (set to `0` in production) |

## 2. Feed real bookings from Firebase

Option A: pull directly from Firestore (Python):
```python
from demand_forecasting.data import load_firestore
from demand_forecasting.service import ForecastService

daily = load_firestore(collection="orders", field_map={
    "pickup_date": "pickupDate", "origin_city": "fromCity",
    "vehicle_type": "vehicleType", "status": "status"})
svc = ForecastService(); svc.set_history(daily); svc.train()
```

Option B: push from a nightly Cloud Function: `POST /v1/bookings` with yesterday's orders. Send a **complete day** per call, because any city or vehicle combination missing from that day is recorded as zero demand.
```json
{ "fuel_price": 284.5,
  "bookings": [ {"pickup_date": "2026-12-14", "origin_city": "Lahore", "vehicle_type": "Pickup", "status": "completed"} ] }
```
Then call `POST /v1/train` once a week.

## 3. Flutter app (customer price quote)

See [`examples/clients/forecast_client.dart`](../examples/clients/forecast_client.dart). Call it next to the existing `buildVehicleBox` price calculation:

```dart
final q = await ForecastClient(baseUrl, apiKey).quote(
  originCity: 'Lahore', vehicleType: 'Mini Truck', pickupDate: date,
  distanceKm: totalDistance, durationS: totalDuration, fuelPrice: fuelPrice,
  vehiclesAvailable: freeVehicles);
price = q['suggested_price_pkr'];   // customer can still bargain
```

## 4. ASP.NET MVC owner dashboard (fleet plan)

See [`examples/clients/ForecastClient.cs`](../examples/clients/ForecastClient.cs). Bind the JSON returned by `/v1/recommendations/fleet` to a table or chart that shows the expected bookings per day and the vehicles needed and short per city.

## 5. Response shapes

`POST /v1/forecast`
```json
[{"date":"2026-12-01","city":"Multan","vehicle_type":"Pickup","expected":8.49,"p10":3.37,"p90":13.6}]
```

`POST /v1/pricing/quote`
```json
{"base_price_pkr":14932,"forecast_bookings":14.05,"capacity_bookings":7.5,
 "surge_multiplier":1.437,"suggested_price_pkr":21457,"note":"advisory; ..."}
```
