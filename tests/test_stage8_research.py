import subprocess

import numpy as np
import pandas as pd
import pytest

from experiments import process_memory
from experiments.stage8_holding import MAX_AGE, OUT, forecast, spells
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


def test_tracking_limit_keeps_exposure_and_only_observed_exits_reduce_survival():
    dates = pd.date_range('2014-01-01', periods=60)
    stake = 100000
    # Three equal 56-day exposures: paid exit, balance-only exit, administrative cap.
    # The fourth wallet opens on day 56 and has no training exposure before day 57.
    tx = pd.DataFrame({
        'user_id': [1, 1, 2, 2, 3, 4],
        'report_date': dates[[0, MAX_AGE, 0, MAX_AGE, 0, MAX_AGE]],
        'yBalance': [0, stake, 0, stake, 0, 0],
        'tBalance': [stake, 0, stake, 0, stake, stake],
        'direct_purchase_amt': [stake, 0, stake, 0, stake, stake],
        'transfer_amt': [0, stake, 0, 0, 0, 0],
    })
    records = spells(tx, dates[0])
    np.testing.assert_array_equal(records[:3, 1], np.full(3, MAX_AGE))
    np.testing.assert_array_equal(records[:3, 4], [1, 1, 0])
    # Collapse weekdays to a single cell so the exact risk denominator is visible.
    cash = forecast(records, MAX_AGE + 1, np.zeros(len(dates), dtype=int), 2, False)
    exposure_days = 3 * MAX_AGE
    first = stake / exposure_days
    np.testing.assert_allclose(cash, [first, first * (1 - 2 / exposure_days)])


@pytest.mark.parametrize('failure', [
    FileNotFoundError('PowerShell unavailable'), subprocess.CalledProcessError(1, 'powershell.exe'),
    subprocess.TimeoutExpired('powershell.exe', 10), 'not a number',
])
def test_windows_unavailable_memory_can_be_serialized_as_null(monkeypatch, caplog, failure):
    monkeypatch.setattr(process_memory.sys, 'platform', 'win32')

    def collect(*args, **kwargs):
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(process_memory.subprocess, 'check_output', collect)
    assert process_memory.peak_rss_mb() is None
    assert 'Peak RSS unavailable' in caplog.text


def test_windows_memory_preserves_bytes_and_decimal_mb(monkeypatch):
    monkeypatch.setattr(process_memory.sys, 'platform', 'win32')
    monkeypatch.setattr(process_memory.subprocess, 'check_output', lambda *a, **kw: '12345000\n')
    assert process_memory.peak_rss_bytes() == 12345000
    assert process_memory.peak_rss_mb() == round(12.345, 2)


def test_ipo_schedule_and_unobserved_deployment():
    notices = timetable()
    assert (notices.announced < notices.subscription).all()
    assert notices.refund.tolist() == list(pd.to_datetime(['2014-07-15', '2014-08-18', '2014-08-19', '2014-09-23']))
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
