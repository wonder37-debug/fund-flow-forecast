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


@pytest.mark.parametrize('damaged', ['stage4', 'stage35'])
def test_reject_modified_cache_before_parsing(tmp_path, monkeypatch, damaged):
    from experiments import stage51

    stage4, stage35 = tmp_path / 'stage4.csv', tmp_path / 'stage35.csv'
    for path in (stage4, stage35):
        path.write_bytes(b'amount\n100\n')
    monkeypatch.setattr(stage51, 'STAGE4_CACHE_SHA256', stage51.sha256(stage4))
    monkeypatch.setattr(stage51, 'STAGE35_CACHE_SHA256', stage51.sha256(stage35))
    (tmp_path / f'{damaged}.csv').write_bytes(b'amount\n101\n')
    with pytest.raises(ValueError, match=f'Backtest cache SHA256 mismatch.*{damaged}.csv'):
        stage51.load_folds(stage4, stage35)


def test_scored_purchase_half_matches_ledger():
    import json
    from decimal import Decimal

    from experiments.stage4 import LEDGER, ROOT
    from experiments.stage35_diagnostics import sha256

    rows = json.loads(LEDGER.read_text(encoding='utf-8'), parse_float=Decimal)['submissions']
    entries = {row['id']: row for row in rows}
    scored = entries['v1_purchase_half']
    assert scored['online']['status'] == 'submitted'
    assert scored['online']['score_source'] == 'user_reported'
    assert sha256(ROOT / scored['csv_path']) == scored['csv_sha256']
    assert scored['online']['score'] == Decimal('140.9074')
    assert scored['online']['score'] - entries['gemini_v1']['online']['score'] == Decimal('0.2236')
