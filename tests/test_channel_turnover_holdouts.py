import json

import numpy as np
import pandas as pd

from experiments.channel_turnover_holdouts import CFG, OUT, walk_forward, summarize


def test_future_month_perturbation_preserves_as_of_predictions():
    original = pd.read_csv(OUT/'channel_panel.csv',parse_dates=['date']).set_index('date')
    modified = original.copy()
    start = pd.Timestamp('2014-06-01')
    modified.loc[start:] *= 5
    a, _ = walk_forward(original)
    b, _ = walk_forward(modified)
    cols = ['weekday','ticket','turnover','local','predicted_users','recent_ticket','shrunk_excess','prior_events']
    pd.testing.assert_frame_equal(a.loc[a.issue<=start,cols],b.loc[b.issue<=start,cols])
    assert not np.allclose(a.loc[a.issue==start,'actual'],b.loc[b.issue==start,'actual'])


def test_archived_event_holdouts_reconcile_to_champion_and_channels():
    daily = pd.read_csv(OUT/'paired_days.csv',parse_dates=['issue','date','paired_date'])
    champ = pd.read_csv(OUT/'reference_daily.csv',parse_dates=['issue','date'])
    source = pd.read_csv(OUT.parent/'chuanyu_generalization/daily_backtest.csv',parse_dates=['report_date'])
    source = source[source.model.eq(CFG['base']) & source.fold.str.startswith('month_')].set_index('report_date')
    for (target,kind), group in champ.groupby(['target','kind']):
        np.testing.assert_allclose(group.champion,source.loc[group.date,target],rtol=0,atol=1e-5)
        permitted = daily.query('target==@target and kind==@kind').date
        np.testing.assert_array_equal(group.loc[~group.date.isin(permitted),'increment'],0)
        np.testing.assert_allclose(group.prediction,group.champion+group.increment,rtol=0,atol=1e-5)
    assert (daily.date.dt.weekday==daily.paired_date.dt.weekday).all()
    assert (daily.issue<=daily.date).all() and daily.date.max()==pd.Timestamp('2014-08-31')
    _,_,decisions = summarize(daily,champ)
    frozen = json.loads((OUT/'decision.json').read_text())
    for a,b in zip(decisions,frozen,strict=True):
        assert a['target']==b['target'] and a['passed']==b['passed']
        for key in set(a)-{'target','passed'}:
            np.testing.assert_allclose(a[key],b[key])
    pair = pd.read_csv(OUT/'pair_attribution.csv')
    assert len(pair)==62
    for a,b in [('users_effect','ticket_effect'),('balance_effect','rate_effect')]:
        np.testing.assert_allclose(pair[a]+pair[b],pair.amount_difference,atol=1e-5)
