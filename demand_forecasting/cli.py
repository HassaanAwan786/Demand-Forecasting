"""Command line interface.

  python -m demand_forecasting.cli generate   # synthetic BackCAPS bookings -> data/
  python -m demand_forecasting.cli train      # train + save model
  python -m demand_forecasting.cli forecast --horizon 14 --city Lahore
  python -m demand_forecasting.cli backtest   # accuracy report vs baselines
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from .data.adapters import aggregate_daily
from .data.synthetic import generate_bookings
from .evaluation import backtest
from .service import ForecastService


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="demand_forecasting")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--seed", type=int, default=42)
    sub.add_parser("train")
    f = sub.add_parser("forecast")
    f.add_argument("--horizon", type=int, default=14)
    f.add_argument("--city", action="append")
    f.add_argument("--vehicle", action="append")
    b = sub.add_parser("backtest")
    b.add_argument("--folds", type=int, default=4); b.add_argument("--horizon", type=int, default=14)
    b.add_argument("--out", default="reports/backtest.json")
    a = p.parse_args(argv)

    svc = ForecastService()
    if a.cmd == "generate":
        bookings, fuel = generate_bookings(seed=a.seed)
        os.makedirs("data", exist_ok=True)
        bookings.to_csv("data/bookings_synthetic.csv", index=False)
        fuel.rename_axis("date").to_csv("data/fuel_price.csv")
        svc.set_history(aggregate_daily(bookings, fuel))
        print(f"{len(bookings):,} bookings -> data/bookings_synthetic.csv; daily table -> {svc.data_path}")
        return

    svc.load(bootstrap_synthetic=True)
    if a.cmd == "train":
        print(json.dumps({k: v for k, v in svc.train().items() if k != "features"}, indent=2))
    elif a.cmd == "forecast":
        if svc.model is None:
            svc.train()
        fc = svc.model.forecast(svc.daily, a.horizon, cities=a.city, vehicle_types=a.vehicle)
        with pd.option_context("display.max_rows", 200, "display.width", 140):
            print(fc)
    elif a.cmd == "backtest":
        r = backtest(svc.daily, folds=a.folds, horizon=a.horizon)
        r.pop("_predictions")
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump(r, fh, indent=2, default=str)
        print(json.dumps(r, indent=2, default=str))


if __name__ == "__main__":
    main()
