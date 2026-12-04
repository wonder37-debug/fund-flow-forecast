import numpy as np
import pandas as pd
import pytest

from experiments.stage7 import daily_transfers
from experiments.stage7_recurrence import move_volume
from experiments.stage7_stock import StockPanel, previous_flows, reconcile
from experiments.stage7_validity import check_fold_metrics, relative_error


def test_recurrence_only_moves_funded_debits_in_each_month():
    dates = pd.date_range('2014-05-30', periods=4)
    base = np.array([[5., 8.], [8., 8.], [10., 8.], [8., 8.]])
    delta = np.array([[-10., -1.], [10., 1.], [-10., -2.], [10., 2.]])
    actual = move_volume(base, delta, dates)
    np.testing.assert_array_equal(actual[:, 0], [0., 13., 0., 18.])
    np.testing.assert_array_equal(actual[:, 1], (base + delta)[:, 1])


def test_missing_transaction_day_and_zero_turnover():
    dates = pd.to_datetime(['2014-04-01', '2014-04-03', '2014-04-04'])
    tx = pd.DataFrame(dict(report_date=dates,user_id=1,yBalance=[0,10,30],tBalance=[10,30,32],
                           total_purchase_amt=[10,20,2],total_redeem_amt=0))
    assert StockPanel(tx).identity['stock_net_max_abs'] == 0
    parent = np.array([[30., 0.], [21., 0.]])
    fixed = reconcile(parent, 1.)
    np.testing.assert_array_equal(fixed[:, 1], [12.5, 12.5])
    np.testing.assert_allclose(fixed.sum(axis=0), [26., 25.])
    np.testing.assert_array_equal(reconcile(parent*0,0), parent*0)


def test_prior_28_calendar_days_exclude_origin_with_gaps():
    dates = pd.date_range('2014-04-01',periods=35)
    history = pd.DataFrame({'purchase':10,'redeem':1},index=dates).drop(dates[12])
    history.loc[dates[28]:] = 1000
    past = previous_flows(history,dates[28])
    assert len(past) == 28 and past.index.max() == dates[27]
    assert past.purchase.sum() == 270


def test_cap_is_per_user_and_day():
    tx = pd.DataFrame(dict(report_date=[1,1,1,2],user_id=[5,5,3,5],transfer_amt=[600000]*4))
    np.testing.assert_array_equal(daily_transfers(tx).ordinary_transfer, [1600000,600000])


@pytest.mark.parametrize('value',[np.nan,np.inf])
def test_rank_metrics_and_error_at_threshold(value):
    row = pd.DataFrame(dict(fold=['may'],cliff=90,linear_cliff=value,weighted_mape=.2,bad_day_rate=.1))
    with pytest.raises(ValueError,match='demo, may, linear_cliff'):
        check_fold_metrics(row,'demo')
    assert relative_error(np.array([110]),np.array([100]))[0] <= .10


def test_empty_account_pairs_are_excluded():
    from experiments.stage7_account_diagnostics import CHANNELS, shared_movements
    dates = pd.date_range('2014-03-01','2014-08-31')
    tx = pd.DataFrame({'user_id':1,'report_date':dates,**{c:1 for c in CHANNELS}})
    result = shared_movements(tx)
    assert result.days.eq(0).all()
    assert result[['same_sign','correlation']].isna().all().all()


def test_account_scorer_rejects_partial_month(tmp_path, monkeypatch):
    from experiments import stage7_account_diagnostics as diagnostics
    dates = pd.date_range('2014-08-01','2014-08-31')
    frame = pd.DataFrame({'date':dates[:-1],'origin':dates[0],'model':'activity','purchase':1,'redeem':1})
    for name in ['direct','account']:
        frame.to_csv(tmp_path/f'{name}_daily.csv',index=False)
    monkeypatch.setattr(diagnostics,'OUT',tmp_path)
    with pytest.raises(ValueError,match='Incomplete month'):
        diagnostics.score_accounts(pd.DataFrame({'purchase':1,'redeem':1},index=pd.date_range('2014-05-01',dates[-1])))
