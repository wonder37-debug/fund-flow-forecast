import numpy as np
import pandas as pd
import pytest

from experiments.stage61 import development_rank, forecast_rows, historical_keys, origin_examples, restore_residual
from experiments.stage4 import fold_windows
from src.models.baselines import DATE_COLUMN
from src.models.tabpfn_ts import LABEL


def test_historical_examples_assign_one_available_label_per_date():
    dates = pd.date_range('2013-07-01', periods=250, name=DATE_COLUMN)
    keys = historical_keys(dates)
    assert keys.index.is_unique
    assert keys.index[-1] == dates[-1]
    assert keys.origin.min() >= dates[83]
    assert set((keys.index - keys.origin).dt.days) == set(range(1, 32))


def test_live_features_cannot_see_future_amounts_or_balance():
    dates = pd.date_range('2013-07-01', periods=130, name=DATE_COLUMN)
    daily = pd.DataFrame({DATE_COLUMN: dates, 'purchase': 100, 'redeem': 50,
                          'tBalance_mean': np.arange(len(dates)) + 1})
    horizon = dates[-5:]
    original = origin_examples(daily, [dates[-6]])
    daily.loc[daily[DATE_COLUMN].isin(horizon), ['purchase', 'redeem', 'tBalance_mean']] = 99999
    pd.testing.assert_frame_equal(origin_examples(daily, [dates[-6]]), original)
    assert LABEL not in original
    assert pd.DatetimeIndex(original[DATE_COLUMN]).equals(pd.date_range(horizon[0], periods=31))
    assert original['balance_7_to_28'].iat[0] > 1


def test_residual_reconstruction_uses_frozen_route_for_special_days():
    rows = pd.DataFrame({'stat_route_special_purchase': [100., 200.], 'is_ordinary': [True, False]})
    assert np.allclose(restore_residual(rows, 'purchase', np.log([2., 2.])), [120., 200.])


def test_backtest_rows_reject_out_of_order_forecasts():
    fold, (family, dates) = next(iter(fold_windows().items()))
    actual = pd.DataFrame({'purchase': 100., 'redeem': 60.}, index=dates)
    aligned = forecast_rows(fold, family, dates, 'example', actual, actual)
    assert len(aligned) == len(dates)
    with pytest.raises(ValueError, match='aligned'):
        forecast_rows(fold, family, dates, 'example', actual, actual.iloc[::-1])


def test_search_ignores_windows_that_end_in_august_and_equalizes_families():
    metrics = pd.DataFrame([
        ('first', 'month', '2014-07-31', 160), ('first', 'month', '2014-06-30', 160),
        ('first', 'weekly', '2014-07-27', 140), ('first', 'weekly', '2014-08-03', 1),
        ('second', 'month', '2014-07-31', 150), ('second', 'month', '2014-06-30', 150),
        ('second', 'weekly', '2014-07-27', 151), ('second', 'weekly', '2014-08-03', 300),
    ], columns=['model', 'family', 'forecast_end', 'cliff'])
    metrics['forecast_end'] = pd.to_datetime(metrics.forecast_end)
    result = development_rank(metrics)
    assert result.index.tolist() == ['second', 'first']
    assert result.to_dict() == {'second': 150.5, 'first': 150}
