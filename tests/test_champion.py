from dataclasses import replace

import numpy as np
import pandas as pd

from src.data.champion import daily_panel
from src.models.champion import ChampionBaseline, aligned_month, forecast_users


def test_membership_uses_only_mature_redemptions_and_keeps_balance_only_users():
    rows = pd.DataFrame({
        "user_id": [1, 2, 3, 1], "report_date": pd.to_datetime(["2014-04-30"] * 3 + ["2014-05-01"]),
        "purchase": [100, 0, 0, 0], "redeem": [0, 0, 0, 5_000_000],
        "consume": [0] * 4, "transfer": [0, 0, 0, 5_000_000],
        "balance": [100, 5, 0, 0], "nonzero": [True, True, False, True]})
    cutoff = pd.Timestamp("2014-04-30")
    old = daily_panel(rows, cutoff)
    pd.testing.assert_frame_equal(old, daily_panel(rows.iloc[:3], cutoff))
    assert old.loc[("small", cutoff), "users"] == 2
    assert old.loc[("large", cutoff), "users"] == 0
    assert daily_panel(rows, pd.Timestamp("2014-05-01")).loc[("large", cutoff), "purchase"] == 100


def test_alignment_and_scale_forecast():
    block = pd.Series(np.arange(1., 32.), index=pd.date_range("2014-07-01", periods=31))
    aligned = aligned_month(block, True)
    assert len(aligned) == 30 and aligned[-1] == 30.5 and block.iloc[-1] == 31
    np.testing.assert_allclose(forecast_users(block, pd.date_range("2014-08-01", periods=3)), [32, 33, 34])


def test_flat_per_capita_reconstruction_across_partial_month():
    dates = pd.date_range("2014-01-01", "2014-05-20", name="report_date")
    users = np.arange(1, len(dates) + 1)
    hist = pd.DataFrame(dict(users=users, purchase=3*users, balance=7*users, consume=users,
                             transfer=4*users, redeem=5*users), index=dates)
    panel = pd.concat({"all": hist}, names=["segment"])
    model = replace(ChampionBaseline(), grouped=False, arima=False)
    future = pd.date_range("2014-05-21", periods=30)
    pred, detail = model.predict(panel, future)
    size = np.arange(users[-1]+1, users[-1]+31)
    np.testing.assert_allclose(pred.purchase, 3*size)
    np.testing.assert_allclose(pred.redeem, 5*size)
    assert len(detail) == 90

def test_long_holiday_uses_piecewise_factor_only_in_last_six_days():
    from src.features.calendar import build_calendar
    from src.models.champion import forecast_series

    cal = build_calendar("2013-07-01", "2014-09-30").set_index("report_date")
    hist = cal.loc[:"2014-08-31"]
    y = pd.Series(100., index=hist.index)
    for date in ["2013-09-25", "2014-01-25"]:
        y.loc[date] = 130.
    for date in ["2013-09-26", "2014-01-26"]:
        y.loc[date] = 70.
    model = replace(ChampionBaseline(), arima=False, week=False, month=False, holiday=False)
    result = forecast_series(y, hist, cal.loc["2014-09-01":], model)
    expected = np.ones(30)
    expected[[24, 25]] = [1.2, .8]
    np.testing.assert_allclose(result.factor, expected)
