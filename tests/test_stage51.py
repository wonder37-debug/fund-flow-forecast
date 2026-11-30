import numpy as np
import pandas as pd
import pytest

from experiments.stage51 import ACTUAL, PRED, checked_fold, multipliers, optimum


def test_expected_points_can_prefer_dense_cluster_over_median():
    # The separated high outcomes yield no points near the dense low cluster.
    ratios = np.array([.91] * 4 + [1.06] + [1.58] * 4)[:, None]
    assert optimum(ratios, 'median')[0] == pytest.approx(1.06)
    for objective in ('exp', 'linear'):
        assert optimum(ratios, objective)[0] == pytest.approx(.91)


def test_maturity_and_identity_for_redeem_and_cold_start():
    dates = pd.date_range('2014-04-01', periods=31)
    bank = pd.DataFrame(100., index=dates, columns=ACTUAL + PRED)
    bank[ACTUAL] = 90.
    forecast = dates[-1:]
    workday = pd.Series(True, index=dates)
    bank.loc[forecast, ACTUAL] = 1e9
    expected = [[.975, 1.]]
    np.testing.assert_allclose(multipliers(bank, forecast, workday, 'purchase_half'), expected)
    np.testing.assert_allclose(multipliers(bank.iloc[:-1], forecast, workday, 'purchase_half'), expected)
    np.testing.assert_array_equal(multipliers(bank, dates[:1], workday, 'exp'), [[1., 1.]])
    with pytest.raises(ValueError, match='one residual'):
        multipliers(pd.concat([bank, bank]), forecast, workday, 'exp')


def test_reject_missing_or_duplicated_forecast_dates():
    dates = pd.date_range('2014-04-01', periods=2)
    frame = pd.DataFrame({'report_date': [dates[0], dates[0]]})
    with pytest.raises(ValueError, match='forecast dates'):
        checked_fold(frame, dates)
