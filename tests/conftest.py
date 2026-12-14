import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from demand_forecasting.data import aggregate_daily, generate_bookings  # noqa: E402


@pytest.fixture(scope="session")
def daily():
    bookings, fuel = generate_bookings(start="2025-01-01", end="2025-08-31", seed=7)
    return aggregate_daily(bookings, fuel)
