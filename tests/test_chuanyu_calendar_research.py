import json

import numpy as np
import pandas as pd
import pytest

from experiments.chuanyu_calendar_research import CFG, OUT, gate, windows
from src.models.calendar_residuals import DAY, calendar_at, design_at, training_rows


def test_calendar_uses_published_schedule_and_marks_reopening():
    with pytest.raises(ValueError, match='announced calendar'):
        calendar_at('2013-07-01', pd.date_range('2013-12-10', periods=30))
    cal = calendar_at('2013-07-01', pd.date_range('2014-01-25', periods=16))
    assert cal.loc['2014-01-26', 'group'] == 'makeup'
    assert cal.loc['2014-01-31', 'group'] == 'holiday'
    assert cal.loc['2014-01-30', 'last_workday']
    assert cal.loc['2014-02-07', 'reopening'] == 7


def test_training_features_do_not_see_their_block_outcomes():
    dates = pd.date_range('2013-07-01', periods=84)
    series = np.arange(100., 184.)
    h = pd.DataFrame(dict(purchase=series, redeem=2*series, transfer_amt=series), index=dates)
    block = dates[42:56]
    changed = h.copy()
    changed.loc[block] *= 3
    first = training_rows(h, 'purchase', CFG).loc[block]
    second = training_rows(changed, 'purchase', CFG).loc[block]
    pd.testing.assert_frame_equal(first.drop(columns='log_ratio'), second.drop(columns='log_ratio'))
    np.testing.assert_allclose(second.log_ratio - first.log_ratio, np.log(3))
    with pytest.raises(ValueError, match='History must end'):
        design_at(changed, block, 'purchase', CFG)


def test_saved_scores_match_daily_forecasts_and_frozen_gate():
    daily = pd.read_csv(OUT / 'daily.csv', parse_dates=['date', 'origin'])
    folds = pd.read_csv(OUT / 'folds.csv', parse_dates=['origin'])
    planned = windows(CFG)
    for panel, dates in planned:
        origin = dates[0] - DAY
        window = daily.query('origin == @origin and panel == @panel')
        for _, group in window.groupby(['model', 'target']):
            pd.testing.assert_index_equal(pd.DatetimeIndex(group.date), dates, check_names=False)
    assert daily.date.nunique() == 325
    assert daily.date.max() == pd.Timestamp('2014-08-31')
    assert len(folds) == 228
    keys = ['panel', 'origin', 'target', 'model', 'regime']
    scores = folds.set_index(keys)
    for key, group in daily.groupby(keys):
        error = (group.prediction / group.actual - 1).abs()
        points = np.where(error <= .30, 300 * np.exp(-4 * error), 0)
        np.testing.assert_allclose(points.mean(), scores.loc[key, 'score'], rtol=1e-9)
        np.testing.assert_allclose(group.prediction.sum() / group.actual.sum() - 1, scores.loc[key, 'bias'], atol=1e-12)
        assert (group.prediction <= 0).sum() == scores.loc[key, 'nonpositive_days']
    negative = daily.loc[daily.prediction <= 0]
    assert list(zip(negative.model, negative.date)) == [('champion', pd.Timestamp('2014-05-26'))]
    saved = json.loads((OUT / 'gate.json').read_text())
    for actual, expected in zip(gate(folds), saved, strict=True):
        assert actual['target'] == expected['target']
        assert actual['passed'] == expected['passed'] == False
        assert actual['early_wins'] == expected['early_wins']
        for observed, archived in zip(actual['checks'], expected['checks'], strict=True):
            assert observed['passed'] == archived['passed']
            assert observed['wins'] == archived['wins']
            for key in ['mean_delta', 'minimum_delta', 'abs_bias_increase']:
                assert observed[key] == pytest.approx(archived[key])
