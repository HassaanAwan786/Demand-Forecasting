import numpy as np
import pandas as pd
import pytest

from demand_forecasting import DemandForecaster
from demand_forecasting.config import CITIES, VEHICLE_TYPES
from demand_forecasting.features import build_training_frame, next_step_history_features, LAG_FEATURES
from demand_forecasting.pk_calendar import calendar_features
from demand_forecasting.pricing import base_price_pkr, surge_multiplier
from demand_forecasting.recommend import fleet_plan


def test_daily_grid_is_complete(daily):
    n_days = daily["date"].nunique()
    assert len(daily) == n_days * len(CITIES) * len(VEHICLE_TYPES)
    assert (daily["demand"] >= 0).all()


def test_train_and_inference_features_match(daily):
    """No train/serve skew: vectorised and step-wise lag features agree."""
    seg = daily[(daily.city == "Lahore") & (daily.vehicle_type == "Pickup")].sort_values("date")
    tf = build_training_frame(seg)
    H = seg["demand"].values[:-1][None, :].astype(float)
    step = next_step_history_features(H)
    last = tf.iloc[-1]
    for f in LAG_FEATURES:
        assert np.isclose(last[f], step[f][0]), f


def test_calendar_knows_eid():
    cal = calendar_features(pd.to_datetime(["2026-03-21", "2026-03-15", "2026-08-14"]))
    assert cal["days_to_eid_fitr"].tolist()[:2] == [0, -6]
    assert cal["is_public_holiday"].tolist() == [1, 0, 1]
    assert cal["is_ramadan"].tolist() == [0, 1, 0]


def test_fyp_price_formula():
    # Pickup, 100 km, 2 h, fuel 280: 100/13*280 + 2.54*2*280 = 2153.8 + 1422.4
    assert base_price_pkr("Pickup", 100, 7200, 280) == int(100 / 13 * 280 + 2.54 * 2 * 280)
    # short trip gets set-up charge
    assert base_price_pkr("Large Truck", 10, 1800, 280) == int(10 / 5 * 280 + 5.68 * 0.5 * 280) + 8000


def test_surge_is_bounded():
    assert surge_multiplier(10, 10) == 1.0
    assert surge_multiplier(1000, 1) == 1.5
    assert surge_multiplier(0, 100) == 0.9
    assert surge_multiplier(5, 0) == 1.5


def test_fit_forecast_save_load(daily, tmp_path):
    m = DemandForecaster(max_iter=60).fit(daily)
    fc = m.forecast(daily, horizon=10)
    assert len(fc) == 10 * len(CITIES) * len(VEHICLE_TYPES)
    assert (fc["p10"] <= fc["expected"]).all() and (fc["expected"] <= fc["p90"]).all()
    assert fc["date"].min() == daily["date"].max() + pd.Timedelta(days=1)
    m.save(str(tmp_path))
    m2 = DemandForecaster.load(str(tmp_path))
    pd.testing.assert_frame_equal(fc, m2.forecast(daily, horizon=10))
    plan = fleet_plan(fc, {"Lahore": {"Pickup": 1}})
    row = plan[(plan.city == "Lahore") & (plan.vehicle_type == "Pickup")].iloc[0]
    assert row["shortfall"] == max(0, row["vehicles_needed_safe"] - 1)


def test_rejects_short_history(daily):
    with pytest.raises(ValueError):
        DemandForecaster().fit(daily[daily["date"] < daily["date"].min() + pd.Timedelta(days=20)])
