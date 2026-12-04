import numpy as np
import pandas as pd
import pytest

from experiments.stage8_holding import OUT, forecast, spells
from experiments.stage8_lots import ledger, project
from experiments.stage8_market import timetable


@pytest.mark.parametrize('youngest', [False, True])
def test_lot_forecast_depends_only_on_past_trades(youngest):
    dates = pd.date_range('2014-01-01', periods=100)
    tx = pd.DataFrame(
        dict(user_id=1, report_date=dates, yBalance=0, total_purchase_amt=100, total_redeem_amt=60)
    )
    tx.loc[60:, 'total_purchase_amt'] *= 10
    full, paid, _, _ = ledger(tx, dates, youngest)
    prior, old_paid, _, _ = ledger(tx.iloc[:60], dates[:60], youngest)
    np.testing.assert_array_equal(paid.sum(axis=1), tx.total_redeem_amt)
    for aged, stale in [(False, False), (True, False), (True, True)]:
        np.testing.assert_array_equal(
            project(full, paid, dates, 60, np.full(30, 100), aged, stale),
            project(prior, old_paid, dates, 60, np.full(30, 100), aged, stale),
        )


def test_open_spells_censored_at_origin():
    dates = pd.date_range('2014-01-01', periods=120)
    day = [0, 7, 35, 41, 65, 75, 86, 95]
    tx = pd.DataFrame(
        dict(
            user_id=1,
            report_date=dates[day],
            yBalance=[0, 100000] * 4,
            tBalance=[100000, 0] * 4,
            direct_purchase_amt=[100000, 0] * 4,
            transfer_amt=[0, 100000] * 4,
        )
    )
    for mode in (True, False):
        a = forecast(spells(tx, dates[0]), 90, dates.weekday.to_numpy(), 15, mode)
        b = forecast(spells(tx[tx.report_date < dates[90]], dates[0]), 90, dates.weekday.to_numpy(), 15, mode)
        np.testing.assert_array_equal(a, b)
        assert a.sum() > 0


def test_ipo_schedule_and_unobserved_deployment():
    notices = timetable()
    assert (notices.announced < notices.subscription).all()
    assert notices.refund.dt.day.tolist() == [15, 18, 19, 23]
    september = pd.read_csv(OUT / 'holding_daily.csv', parse_dates=['date']).query("fold=='september'")
    assert september.date.tolist() == list(pd.date_range('2014-09-01', '2014-09-30'))
    assert september.actual_cashout.isna().all()
    f = (
        pd.read_csv(OUT / 'ipo_daily.csv')
        .query("fold=='month_2014-06' and model=='notice'")
        .sort_values('date')
    )
    anchor = (
        pd.read_csv(OUT.parent / 'stage7/baseline.csv').query("fold=='month_2014-06'").sort_values('date')
    )
    np.testing.assert_allclose(f[['purchase', 'redeem']], anchor[['purchase', 'redeem']], rtol=1e-14)
