"""Event benchmark: AI vs baselines vs the theoretical noise floor around Eid.
Run from repo root after `python -m demand_forecasting.cli generate`.
"""
import numpy as np, pandas as pd, sys
sys.path.insert(0,'.')
from demand_forecasting.data.synthetic import generate_bookings, expected_demand, fuel_price_series
from demand_forecasting.data.adapters import aggregate_daily
from demand_forecasting.evaluation import backtest
rng=np.random.default_rng(42)
daily=pd.read_csv('data/daily_demand.csv',parse_dates=['date'])
dates=pd.date_range("2024-01-01","2026-11-30")
fuel=daily.groupby('date').fuel_price.first()
lam=expected_demand(dates, fuel.reindex(dates))
for name,end in [("Eid-ul-Fitr 2026 (Mar)","2026-03-30"),("Eid-ul-Adha 2026 (May)","2026-06-05"),("Normal (Oct-Nov 2026)","2026-11-30")]:
    d=daily[daily.date<=end]
    r=backtest(d,folds=2,horizon=14); p=r.pop('_predictions')
    m=p.merge(lam,on=['date','city','vehicle_type'])
    oracle=100*np.abs(m.lam-m.demand).sum()/m.demand.sum()
    s=r['segment_level']; c=r['city_level']
    print(f"{name}: AI {s['AI model (gradient boosting)']['WAPE_%']} | MA28 {s['Moving average (28 days)']['WAPE_%']} | SN {s['Seasonal naive (last week)']['WAPE_%']} | oracle(noise floor) {oracle:.1f} | city AI {c['AI model']['WAPE_%']} vs SN {c['Seasonal naive']['WAPE_%']} | cov {r['p10_p90_interval_coverage_%']}")
