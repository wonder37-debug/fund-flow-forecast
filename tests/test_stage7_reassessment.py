import hashlib
import json

import numpy as np
import pandas as pd

from experiments.stage7 import BASE, ROOT
from experiments.stage7_accounts import OUT
from experiments.stage7_recurrence import adjustment, schedules
from experiments.stage7_settlement import holiday_design, long_weekend_dates
from experiments.stage7_stock import StockPanel, reconcile
from src.features.calendar import build_calendar


def test_score_and_limited_event_export():
    entries = json.loads((ROOT / 'results/submissions/online_submissions.json').read_text())['submissions']
    indexed = {entry['model']: entry for entry in entries}
    times = indexed['timesfm_direct_total_consensus50']
    assert times['online']['score'] == 132.3999 and times['online']['score_source'] == 'user_reported'
    base = pd.read_csv(BASE, header=None)
    scored = pd.read_csv(ROOT / times['csv_path'], header=None)
    pd.testing.assert_frame_equal(base[[0, 1]], scored[[0, 1]])
    assert (base[2] != scored[2]).sum() == 30
    entry = indexed['long_weekend_settlement']
    path = ROOT / entry['csv_path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['csv_sha256']
    assert entry['online']['score'] == 134.0828 and entry['online']['score_source'] == 'user_reported'
    candidate = pd.read_csv(path, header=None)
    np.testing.assert_array_equal(candidate[0], base[0])
    modified = (base[[1, 2]] != candidate[[1, 2]]).any(axis=1)
    assert candidate[0][modified].tolist() == [20140905, 20140908, 20140909]
    days = pd.read_csv(OUT / 'settlement_daily.csv').query("fold=='september' and model=='hybrid_settlement'")
    np.testing.assert_array_equal(
        candidate.loc[modified, [1, 2]], np.floor(days[['purchase', 'redeem']].to_numpy()[modified] + 0.5)
    )


def test_calendar_mass_and_scope():
    calendar = build_calendar('2014-08-25', '2014-09-16').set_index('report_date')
    shock = pd.DataFrame(holiday_design(calendar)['settlement'], index=calendar.index)
    np.testing.assert_equal(shock.sum().to_numpy(), [0, 0])
    np.testing.assert_equal(shock.loc['2014-09-08'].to_numpy(), [-1, -3])
    target = long_weekend_dates(calendar)
    assert list(calendar.index[target].day) == [5, 8, 9]
    calendar.loc['2014-09-07', 'is_workday'] = True
    assert not long_weekend_dates(calendar).any()


def test_future_recurrences_do_not_enter_forecast():
    dates = pd.to_datetime(['2014-01-15', '2014-02-15', '2014-03-15', '2014-04-15', '2014-05-15'])
    tx = pd.DataFrame({'user_id': 7, 'report_date': dates, 'consume_amt': 5000})
    start = pd.Timestamp('2014-05-01')
    horizon = pd.date_range(start, periods=31)

    def predict(source):
        events = schedules(source, 'consume_amt').assign(channel='consume_amt')
        return adjustment(events, start, horizon)

    pred = predict(tx)
    np.testing.assert_array_equal(pred, predict(tx[tx.report_date < start]))
    assert pred[:, 1].max() > 0
    np.testing.assert_allclose(pred.sum(axis=0), 0, atol=1e-9)


def test_balance_constraint_and_future_invariance():
    dates = pd.date_range('2013-07-01', periods=120)
    tx = pd.DataFrame(
        {
            'report_date': dates,
            'user_id': 1,
            'tBalance': np.arange(1, 121) * 100,
            'yBalance': np.arange(120) * 100,
            'total_purchase_amt': 200,
            'total_redeem_amt': 100,
        }
    )
    k = 90
    full = StockPanel(tx)
    short = StockPanel(tx.iloc[:k])
    assert full.identity['stock_net_max_abs'] == 0
    for grouped in (True, False):
        np.testing.assert_equal(full.predict(k, grouped), short.predict(k, grouped))
    parent = np.array([[30.0, 20.0], [21.0, 35.0]])
    pred = reconcile(parent, 10)
    np.testing.assert_allclose(pred.sum(), parent.sum())
    np.testing.assert_allclose(pred[:, 0].sum() - pred[:, 1].sum(), 10)
    np.testing.assert_allclose(pred[0] / pred[1], parent[0] / parent[1])


def test_account_training_label_cutoffs():
    for name in ('account', 'direct'):
        rows = pd.read_csv(OUT / f'{name}_fits.csv', parse_dates=['origin', 'last_train_label'])
        expected = pd.MultiIndex.from_product([
            pd.date_range('2013-12-01','2014-09-01',freq='MS'),
            ['direct'] if name == 'direct' else ['recent','activity','enriched'],
            ['total_purchase_amt','consume_amt','transfer_amt'],
        ])
        assert rows.set_index(['origin','model','channel'],verify_integrity=True).index.sort_values().equals(expected.sort_values())
        assert (rows.last_train_label < rows.origin).all()
        assert rows.loc[rows.origin == pd.Timestamp('2014-09-01'), 'known_actual'].isna().all()
        assert rows.loc[rows.origin < pd.Timestamp('2014-09-01'), 'known_actual'].notna().all()
