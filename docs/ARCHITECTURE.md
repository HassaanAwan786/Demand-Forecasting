# Demand Forecasting Module: Architecture

- **Project:** AI Demand Forecasting for BackCAPS Logistics bookings
- **Builds on:** *BackCAPS Logistics: Revolutionizing the Transportation Industry* (Final Year Project, BS Software Engineering, Capital University of Science and Technology)
- **Module version:** 1.0.0

---

## 1. Summary

BackCAPS Logistics is a booking platform for heavy transport vehicles (HTVs) in Pakistan. Customers book Pickups, Mini Trucks, 2-Axle Trucks and Large Trucks. Fleet owners manage drivers and vehicles, and drivers find jobs. The FYP digitised **booking**. This module adds **prediction**: it uses AI to estimate how many bookings will arrive in each city for each vehicle type over the next 1–90 days, gives a confidence range for each estimate, and turns the estimates into two decisions:

1. **Fleet planning:** how many vehicles each city needs, and where there will be a shortfall.
2. **Demand-aware pricing:** a bounded multiplier applied on top of the FYP's fuel-based price formula.

The module is **integrable**. It runs as an independent microservice with a REST API, so the existing Flutter mobile app, the ASP.NET MVC web portal or any other booking system can use it without changing their own architecture.

## 2. Problem it solves

| Problem in Pakistani freight today | Consequence | What forecasting changes |
|---|---|---|
| Demand swings sharply around **Eid ul Fitr / Eid ul Adha**, harvests and month-end | Trucks are unavailable when customers need them most, and stand idle on Eid days | Owners know days in advance which cities and vehicle types will spike |
| Fleet owners place vehicles by gut feeling | Empty return trips and wasted fuel | The `fleet_plan` output gives the vehicles needed per city |
| Prices are fixed by a fuel formula only | Under-pricing at peaks, no incentive to move supply | An advisory, capped surge multiplier based on forecast demand vs. available fleet |
| Rejected or cancelled requests are invisible | Unmet demand is never measured | The module counts **all booking requests** as demand, not just completed trips |

## 3. High-level architecture

```mermaid
flowchart LR
  subgraph Clients["BackCAPS clients (existing FYP)"]
    A[Flutter mobile app<br/>Customer / Owner / Driver]
    B[ASP.NET MVC web portal<br/>Owner dashboard]
  end
  subgraph Firebase["Firebase (existing FYP backend)"]
    F[(Firestore<br/>orders collection)]
  end
  subgraph DF["Demand Forecasting microservice (this repo)"]
    API[REST API<br/>FastAPI + API-key auth]
    SVC[Service layer<br/>history + model lifecycle]
    ING[Data adapters<br/>Firestore / CSV / API]
    FE[Feature engineering<br/>lags, rolling stats,<br/>Pakistan calendar]
    ML[AI model<br/>Gradient-boosted trees<br/>mean + P10 + P90]
    REC[Decision layer<br/>fleet plan + surge pricing]
    ST[(Model store<br/>joblib + metadata.json)]
  end
  A -- "price quote, demand hints" --> API
  B -- "forecast dashboard, fleet plan" --> API
  A -- writes orders --> F
  F -- "nightly export" --> ING
  API --> SVC --> ING --> FE --> ML --> REC --> API
  ML <--> ST
```

The module follows the same **layered architecture** as the FYP (presentation → business logic → service → data access), so it fits in without friction:

| Layer | FYP (existing) | Demand Forecasting module |
|---|---|---|
| Presentation | Flutter screens, ASP.NET views | REST endpoints + auto-generated Swagger UI (`/docs`) |
| Business logic | Providers / controllers | `service.py`, `recommend.py`, `pricing.py` |
| Service | Firebase, Google Maps APIs | `models/forecaster.py` (AI), `evaluation.py` |
| Data access | Firestore, Cloud Storage | `data/adapters.py` (Firestore, CSV, API payloads) |

## 4. Component breakdown

| Component | File | Responsibility |
|---|---|---|
| Configuration | `config.py` | Cities, vehicle specs **copied from the FYP pricing code** (km/litre, idle consumption, set-up charge), surge guard-rails |
| Pakistan calendar | `pk_calendar.py` | Eid ul Fitr, Eid ul Adha, Ramadan, Ashura, national holidays, wheat, cotton and sugarcane seasons, monsoon |
| Data adapters | `data/adapters.py` | Turn raw bookings into a complete *date × city × vehicle type* demand grid. Firestore reader with a configurable field mapping |
| Synthetic generator | `data/synthetic.py` | Cold-start data that follows the BackCAPS `orders` schema (see §9) |
| Feature engineering | `features.py` | Lags (1, 7, 14, 28 days), rolling mean/std, calendar and event features, fuel price, segment codes |
| AI forecaster | `models/forecaster.py` | Trains three gradient-boosted models; recursive multi-day forecasting; save/load; explainability |
| Baselines | `models/baselines.py` | "Same day last week" and 28-day average: what a human planner would do |
| Evaluation | `evaluation.py` | Rolling-origin backtest; WAPE, MAE, RMSE, bias, interval coverage |
| Decisions | `recommend.py`, `pricing.py` | Fleet sizing, shortfall detection, surge multiplier, FYP base price |
| Service | `service.py` | Thread-safe history store, ingest, train, model lifecycle |
| API | `api.py` | REST integration surface with API-key security |
| CLI | `cli.py` | `generate`, `train`, `forecast`, `backtest` |

## 5. Data flow

```mermaid
sequenceDiagram
  participant App as Flutter / Web app
  participant FS as Firestore (orders)
  participant DF as Forecast API
  participant M as AI model
  App->>FS: Customer places booking (existing FYP flow)
  Note over FS,DF: Nightly (cron / Cloud Scheduler)
  FS->>DF: POST /v1/bookings (yesterday's requests)
  DF->>M: POST /v1/train (weekly retrain)
  M-->>DF: new model version + metadata
  App->>DF: POST /v1/forecast {horizon: 14, city: Lahore}
  DF-->>App: expected, P10, P90 per day per vehicle type
  App->>DF: POST /v1/pricing/quote {route, vehicle, date, fleet}
  DF-->>App: base price (FYP formula) x surge multiplier
```

### 5.1 Demand definition
Demand is the **count of booking requests** per *pickup date × origin city × vehicle type*, including cancelled and rejected requests. If the model were trained only on completed trips, it would learn the fleet's capacity limit rather than what customers actually wanted.

### 5.2 Data model

```mermaid
erDiagram
  BOOKING {
    string booking_id
    datetime created_at
    date pickup_date
    string origin_city
    string destination_city
    string vehicle_type
    string goods_type
    string loading_type
    float distance_km
    int price_pkr
    string status
  }
  DAILY_DEMAND {
    date date
    string city
    string vehicle_type
    int demand
    float fuel_price
  }
  FORECAST {
    date date
    string city
    string vehicle_type
    float expected
    float p10
    float p90
  }
  BOOKING }o--|| DAILY_DEMAND : "aggregated into"
  DAILY_DEMAND ||--o{ FORECAST : "model predicts"
```

## 6. The AI model

### 6.1 Why gradient-boosted trees
| Option considered | Verdict |
|---|---|
| ARIMA / Prophet per series | Needs one model per city × vehicle (32+ models). Each series is short and noisy, and these models handle event interactions poorly |
| LSTM / Transformer | Data-hungry and hard to explain to fleet owners. Not justified at the platform's current data volume |
| **Global gradient-boosted trees (chosen)** | One model learns all series together, so small cities like Quetta benefit from patterns learned in Karachi. Handles non-linear event effects. Fast on a CPU. Explainable through feature importance |

Implementation: scikit-learn `HistGradientBoostingRegressor` with native categorical support for city and vehicle type.

### 6.2 Three models, one feature set
| Model | Loss | Output | Used for |
|---|---|---|---|
| `mean` | Poisson | Expected bookings (always ≥ 0, suited to counts) | Main forecast, pricing |
| `p10` | Quantile 0.10 | Pessimistic bound | Minimum commitment |
| `p90` | Quantile 0.90 | Optimistic bound | "Safe" fleet size (enough 9 days out of 10) |

### 6.3 Features (24)

| Group | Features | Why |
|---|---|---|
| Segment | `city_code`, `vehicle_code` | Each city and vehicle type has its own level and patterns |
| Recent history | `lag_1`, `lag_7`, `lag_14`, `lag_28`, `roll_mean_7`, `roll_mean_28`, `roll_std_7` | Momentum, weekly cycle, volatility |
| Calendar | `dow`, `month`, `day_of_month`, `day_of_year`, `is_sunday`, `is_month_end` | Sunday slump, month-end business shipping |
| Pakistan events | `days_to_eid_fitr`, `days_to_eid_adha`, `is_ramadan`, `is_public_holiday` | Pre-Eid surge, Eid shutdown, Adha livestock movement |
| Agriculture | `wheat_harvest`, `cotton_season`, `sugarcane_season` | Truck demand in Multan, Faisalabad and Lahore |
| Weather | `monsoon` | Rain and flood slowdown |
| Economy | `fuel_price` | Price elasticity of freight demand |

The domain knowledge goes into the features, and the model learns how strongly each feature matters in each city.

**Train/serve consistency:** lag features are computed in two ways: vectorised for training, and step-by-step for forecasting. A unit test (`test_train_and_inference_features_match`) checks that both give identical values, which prevents the common "train/serve skew" bug.

### 6.4 Multi-day forecasting
Forecasts are **recursive**. The model predicts day t+1, appends that prediction to the history, then predicts day t+2, and so on, up to 90 days. The calendar features for future dates are known in advance (Eid dates, harvest seasons), so the model can anticipate an Eid spike weeks ahead.

### 6.5 Explainability (what the model relies on)
Permutation importance on the trained model (higher means the feature matters more):

| Rank | Feature | Importance |
|---|---|---|
| 1 | `roll_mean_28` (recent level) | 0.629 |
| 2 | `dow` (day of week) | 0.136 |
| 3 | `is_public_holiday` | 0.084 |
| 4 | `city_code` | 0.071 |
| 5 | `vehicle_code` | 0.069 |
| 6 | `roll_mean_7` | 0.028 |
| 7 | `day_of_month` | 0.020 |
| 8 | `days_to_eid_fitr` | 0.015 |
| 9 | `fuel_price` | 0.014 |
| 10 | `days_to_eid_adha` | 0.014 |

Run `DemandForecaster.feature_importance(daily)` to reproduce this table.

## 7. Evaluation

### 7.1 Method: rolling-origin backtest
At each cut-off date the model is trained **only on data before that date**, forecasts the next 14 days, and is scored against what actually happened. This is repeated over several windows. It mirrors real deployment and avoids look-ahead bias.

Metric: **WAPE** (Weighted Absolute Percentage Error) = Σ|actual − forecast| / Σ actual. Lower is better. WAPE is the standard metric for demand data, because unlike MAPE it stays defined on zero-demand days.

### 7.2 Results (synthetic BackCAPS-schema data, 32 series, 14-day horizon)

**Normal period (Oct–Nov 2026, 4 folds, 1,792 forecast points)**

| Method | Segment WAPE | City-level WAPE |
|---|---|---|
| Seasonal naive ("same as last week") | 55.7 % | 32.1 % |
| Moving average (28 days) | 42.1 % | — |
| **AI model** | **40.5 %** | **21.4 %** |

* **27 % lower error** than "same as last week" at the segment level, and 33 % lower at city level.
* **P10–P90 interval coverage: 81.5 %** (target 80 %). The uncertainty bands are well calibrated.

**Event periods (2 folds each)**

| Window | AI | Moving avg | Seasonal naive | Theoretical best (noise floor) |
|---|---|---|---|---|
| Eid ul Fitr 2026 | **45.0 %** | 52.9 % | 66.1 % | 42.2 % |
| Eid ul Adha 2026 | **40.6 %** | 49.7 % | 66.0 % | 37.2 % |
| Normal Oct–Nov 2026 | **39.9 %** | 42.1 % | 56.5 % | 38.4 % |

**How to read this table.** Daily bookings for one vehicle type in one city are small counts (about 2–20 per day), so part of the error is pure randomness that no model can predict. The *noise floor* is the error a perfect model would still make, because the synthetic generator knows the true expected demand. The AI model comes within **1.5–3.5 points of that floor**. Around Eid, where planning matters most, it beats a simple average by about 8–9 points and "same as last week" by about 21–25 points.

Reproduce:
```bash
python -m demand_forecasting.cli generate
python -m demand_forecasting.cli backtest          # -> reports/backtest.json
python examples/benchmark_events.py               # Eid / noise-floor table
```

> **Honesty note:** these numbers come from synthetic data generated with the assumptions listed in §9, not from real BackCAPS customers. They show that the pipeline and the model work correctly. Accuracy on real orders has to be measured once enough real history has been collected (target: at least 6 months), using the same `backtest` command.

## 8. Decision layer

### 8.1 Fleet plan
For each city × vehicle type over the forecast window:

```
vehicles_needed_typical = ceil( max_day(expected) / trips_per_day )
vehicles_needed_safe    = ceil( max_day(P90)      / trips_per_day )
shortfall               = max(0, vehicles_needed_safe − vehicles_available)
```
`trips_per_day`: Pickup 3, Mini Truck 2.5, 2-Axle 1.5, Large Truck 1 (configurable).

### 8.2 Demand-aware pricing
The FYP price formula is kept exactly as in the Flutter code:

```
base = (distance_km / km_per_litre) × fuel + idle_l_per_hour × hours × fuel
       (+ set-up charge 2,000 / 4,000 / 6,000 / 8,000 PKR if distance < 25 km)
```
The AI adds a multiplier on top of it:

```
ratio      = forecast_bookings / (vehicles_available × trips_per_day)
multiplier = clip( 1 + 0.5 × (ratio − 1),  0.90, 1.50 )
price      = base × multiplier
```
Guard-rails: the multiplier is capped at ×1.5 to protect customers and floored at ×0.9 to protect drivers. The output is **advisory**, and the FYP's bargaining feature, which lets customers offer a price, stays intact.

## 9. Cold start: synthetic data

A new platform has no history. To build, test and demonstrate the system before real data exists, `data/synthetic.py` generates booking records with the same schema as the BackCAPS `orders` collection. Assumptions encoded in the generator:

* City volumes (Karachi > Lahore > Islamabad, Faisalabad > … > Quetta). Vehicle mix: 40 % Pickup, 30 % Mini, 20 % 2-Axle, 10 % Large
* Platform growth of about 18 % per year. Weekly cycle with Sunday at 0.6× and Monday at 1.1×. Month-end at 1.1×
* Pre-Eid ul Fitr surge (1.35×), Eid shutdown (0.25×), Ramadan dip. Eid ul Adha: small-vehicle livestock surge (1.6×)
* Wheat harvest (Apr–May), cotton (Sep–Nov) and sugarcane (Nov–Mar) boosts for heavy trucks in agricultural cities
* Monsoon slowdown in Karachi and Lahore. Fuel-price elasticity of −0.4. Fortnightly fuel-price revisions
* Over-dispersed Gamma-Poisson noise, which is more realistic than plain Poisson noise
* Booking price computed with the FYP formula. Cancelled and rejected statuses included

Once real data arrives, `load_firestore()` replaces the generator and nothing else changes.

## 10. Integration options

| Option | When to use | How |
|---|---|---|
| **REST microservice** (recommended) | Flutter app, ASP.NET portal, any language | `docker run` → call `/v1/*` (see [INTEGRATION.md](INTEGRATION.md)) |
| **Python library** | Back-office analytics, notebooks | `from demand_forecasting import DemandForecaster` |
| **Batch CLI** | Nightly jobs, reports | `python -m demand_forecasting.cli train / forecast` |

### API surface
| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Liveness, model status, last data date |
| GET | `/v1/meta` | Supported cities and vehicle types, model metadata |
| POST | `/v1/bookings` | Ingest new booking requests |
| POST | `/v1/train` | Retrain on the full history |
| POST | `/v1/forecast` | Daily expected / P10 / P90 per city × vehicle type |
| POST | `/v1/recommendations/fleet` | Fleet plan, shortfall and daily surge schedule |
| POST | `/v1/pricing/quote` | FYP base price × AI multiplier for one booking |

## 11. Deployment and MLOps

```mermaid
flowchart LR
  S[Cloud Scheduler / cron<br/>daily 01:00 PKT] --> E[Export yesterday's<br/>Firestore orders]
  E --> I[POST /v1/bookings]
  I --> W{Sunday?}
  W -- yes --> T[POST /v1/train]
  T --> B[Backtest report<br/>reports/backtest.json]
  B --> G{WAPE not worse<br/>than last model?}
  G -- yes --> P[Promote model]
  G -- no --> R[Keep previous model<br/>+ alert admin]
  W -- no --> D[Serve forecasts]
  P --> D
```

* **Container:** `Dockerfile` (Python 3.11 slim) runs uvicorn on port 8000. It can be deployed to Cloud Run next to the existing Firebase project.
* **Security:** set `DF_API_KEY`, and every `/v1/*` call must then send an `X-API-Key` header. Firebase service-account keys are passed through environment variables and never committed.
* **Versioning:** every model is saved with `metadata.json` (training window, row count, parameters, timestamp).
* **Performance:** training on about 33,000 rows takes seconds on a laptop CPU. A 14-day forecast for all 32 series takes well under a second.

## 12. Quality assurance
13 automated tests (`pytest`) cover:
* Completeness of the data grid
* Train/serve feature parity
* Eid and holiday calendar correctness
* The exact FYP price formula, including the short-distance set-up charge
* Surge guard-rails
* Forecast shape and ordering (P10 ≤ expected ≤ P90)
* Save/load reproducibility
* All API endpoints, including validation and API-key enforcement

## 13. Limitations and future work
* **Real-data validation** is the next milestone. The reported accuracy is measured on synthetic data.
* Islamic holiday dates depend on moon sighting, so they should be updated yearly or from an admin panel.
* Uncertainty bands come from the one-step quantile models and do not widen for far horizons. Planned fix: horizon-aware conformal calibration.
* Planned extensions: route-level (origin → destination) forecasts for back-haul matching; weather and road-closure feeds; integration with the FYP's Route Guidance system, so that forecast demand feeds directly into route and load planning.

## 14. Contribution statement (for presentation)
* **Problem framing:** demand forecasting for Pakistani HTV logistics, with demand defined as *all requests* (including unmet demand).
* **Domain-aware AI:** Pakistan-specific event features (Eid, Ramadan, harvest seasons, monsoon, fuel revisions) combined with a global gradient-boosting model that produces calibrated uncertainty bands.
* **From prediction to decision:** fleet sizing and a guarded surge multiplier layered on top of the FYP's own pricing formula.
* **Engineering:** an integrable microservice, a rigorous backtest against baselines and a noise floor, 13 automated tests, Docker deployment, and an API-key-secured REST interface.
