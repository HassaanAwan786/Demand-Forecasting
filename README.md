# Demand Forecasting for Bookings

An **AI module that predicts booking demand** for logistics platforms. It is built as an integrable extension of my Final Year Project, **BackCAPS Logistics**, a platform for booking heavy transport vehicles (Pickup, Mini Truck, 2-Axle Truck, Large Truck) across Pakistan.

The module forecasts how many bookings each **city × vehicle type** will receive over the next 1–90 days, with an expected value and a P10–P90 confidence range. It then turns the forecasts into decisions: **how many vehicles to position where**, and a **demand-aware price multiplier** applied on top of the FYP's fuel-based price formula.

```
Firestore bookings ─► features (lags, Eid, harvests, monsoon, fuel) ─► gradient-boosted AI
                                                                       │
                 Flutter app / ASP.NET portal ◄── REST API ◄── forecasts + fleet plan + pricing
```

**Full architecture, design decisions and evaluation: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**

## Highlights
* **Domain-aware AI:** a global gradient-boosting model with Pakistan-specific features (Eid ul Fitr and Eid ul Adha, Ramadan, wheat, cotton and sugarcane seasons, monsoon, fuel-price revisions)
* **Uncertainty, not just a number:** separate quantile models give calibrated P10 and P90 bounds (81.5 % coverage against an 80 % target)
* **Measured against baselines:** a rolling-origin backtest shows **27 % lower error** than "same as last week". Around Eid the error is about **20 points lower**, and the model comes within 1.5–3.5 points of the theoretical noise floor *(synthetic data; see the honesty note in the architecture doc)*
* **Prediction to decision:** fleet sizing, shortfall alerts and a capped (×0.9–×1.5) surge multiplier
* **Integrable:** a REST microservice (FastAPI, API-key auth, Docker), Flutter and C# client examples, and a Firestore adapter
* **Tested:** 13 automated tests, including train/serve feature parity and the exact FYP price formula

## Quick start
```bash
pip install -r requirements-dev.txt
python -m demand_forecasting.cli generate        # synthetic BackCAPS bookings (cold start)
python -m demand_forecasting.cli train
python -m demand_forecasting.cli forecast --horizon 7 --city Lahore
python -m demand_forecasting.cli backtest        # accuracy vs baselines -> reports/backtest.json
pytest -q
```

Run the API:
```bash
uvicorn demand_forecasting.api:app --port 8000   # open http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/v1/forecast -H 'content-type: application/json' \
     -d '{"horizon_days": 7, "cities": ["Karachi"], "vehicle_types": ["Pickup"]}'
```

## API
| Endpoint | Purpose |
|---|---|
| `GET /health` | Status, model trained, last data date |
| `POST /v1/bookings` | Ingest new booking requests |
| `POST /v1/train` | Retrain the model |
| `POST /v1/forecast` | Expected / P10 / P90 bookings per day |
| `POST /v1/recommendations/fleet` | Vehicles needed, shortfall, surge schedule |
| `POST /v1/pricing/quote` | FYP base price × AI demand multiplier |

Integration details for Flutter, ASP.NET and Firebase: [docs/INTEGRATION.md](docs/INTEGRATION.md)

## Project structure
```
demand_forecasting/
  config.py           cities, vehicle specs from the FYP pricing code
  pk_calendar.py      Pakistan events and seasons
  features.py         feature engineering (train & serve)
  models/forecaster.py  AI model (mean + P10 + P90)
  models/baselines.py   seasonal naive, moving average
  evaluation.py       rolling-origin backtest
  recommend.py        fleet plan + surge schedule
  pricing.py          FYP price formula + multiplier
  data/               Firestore / CSV adapters, synthetic generator
  service.py, api.py, cli.py
docs/                 ARCHITECTURE.md, INTEGRATION.md
examples/             Flutter (Dart) + ASP.NET (C#) clients, event benchmark
tests/                pytest suite
```

## Status
Version 1.0.0. The pipeline is complete and tested on synthetic data that follows the BackCAPS order schema. The next milestone is validating accuracy on real BackCAPS bookings.

## License
MIT
