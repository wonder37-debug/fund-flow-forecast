import numpy as np
import pandas as pd
import pytest

from experiments.stage52 import EQUAL, columns, evaluate, fit_weights, mature
from experiments.stage52_members import MEMBERS, calendar_features


def test_weights_follow_each_target_and_shrink():
    n = 30
    frame = pd.DataFrame(np.ones((n, 2)), columns=columns('actual'))
    for i, member in enumerate(MEMBERS):
        frame[columns(member)] = np.tile([1. if i == 0 else 2., 1. if i == 3 else 2.], (n, 1))
    best = fit_weights(frame, 'minisofts', 'full')
    np.testing.assert_array_equal(best, [[1, 0, 0, 0], [0, 0, 0, 1]])
    np.testing.assert_allclose(fit_weights(frame, 'minisofts', 'score'), EQUAL + .25 * (best - EQUAL))
    np.testing.assert_allclose(fit_weights(frame.iloc[:0], 'minisofts', 'score'), [EQUAL, EQUAL])


def test_future_labels_and_overlapping_windows_do_not_change_deployment():
    def fold(start, size, name, family):
        dates = pd.date_range(start, periods=size)
        frame = pd.DataFrame({'date': dates, 'fold': name, 'family': family})
        for i, member in enumerate(('actual', *MEMBERS, 'soft_calendar', 'soft_masked', 'periodic_calendar', 'periodic_masked')):
            frame[columns(member)] = np.tile([110. + i, 95. - i], (size, 1))
        return frame

    warm = fold('2014-04-01', 30, 'warm', 'warm')
    window = fold('2014-04-20', 30, 'window', 'weekly')
    month = fold('2014-05-01', 31, 'month', 'month')
    deployment = fold('2014-05-10', 30, 'new', 'deploy')
    data = pd.concat([warm, window, month, deployment], ignore_index=True)
    _, choices, before = evaluate(data)
    changed = data.family.eq('weekly') | data.date.ge('2014-05-10')
    data.loc[changed, columns('actual')] *= 10
    _, _, after = evaluate(data)
    for policy in before:
        pd.testing.assert_frame_equal(before[policy], after[policy])
    assert set(choices.loc[choices.fold.eq('new'), 'history_days']) == {39}
    with pytest.raises(ValueError, match='Duplicated'):
        mature(pd.concat([warm, warm]).set_index('date'), deployment.date.min())


def test_calendar_decoder_and_causal_weekday_base():
    torch = pytest.importorskip('torch')
    from experiments.stage52_calendar import CalendarSOFTS, residual_window

    dates = pd.date_range('2014-09-01', periods=30)
    calendar = calendar_features(dates)
    assert calendar[7, 5] == 1 and calendar[27, 6] == 1  # Mid-Autumn and Sunday makeup
    amounts = np.arange(1, 121).reshape(60, 2)
    previous = residual_window(amounts, 28, 30)
    amounts[28:] *= 99
    for a, b in zip(previous, residual_window(amounts, 28, 30)):
        np.testing.assert_array_equal(a, b)
    torch.manual_seed(42)
    model = CalendarSOFTS(calendar.shape[-1])
    past = torch.zeros(1, 28, calendar.shape[-1] + 2)
    known = torch.tensor(calendar[None], dtype=torch.float32)
    a = model(past, known)
    known[:, 4] = 0
    b = model(past, known)
    assert a.shape == (1, 30, 2)
    torch.testing.assert_close(a[:, :4], b[:, :4])
    assert not torch.equal(a[:, 4], b[:, 4])


def test_published_controls_reproduce_stage51_and_no_candidate_passes():
    from experiments.stage4 import ROOT
    from experiments.stage52 import release

    scores = pd.read_csv(ROOT / 'results/metrics/stage52/fold_metrics.csv')
    previous = pd.read_csv(ROOT / 'results/metrics/stage51/fold_metrics.csv')
    for current, historical in [('v1', 'v1'), ('v1_cal', 'purchase_half')]:
        actual = scores[scores.model.eq(current)].set_index('fold').sort_index()
        expected = previous[previous.model.eq(historical)].set_index('fold').sort_index()
        fields = actual.select_dtypes('number').columns
        pd.testing.assert_frame_equal(actual[fields], expected[fields], check_exact=True)
    assert release(scores) is None


def test_scored_hybrid_file_and_forward_target_metrics():
    import hashlib
    import json
    from decimal import Decimal
    from experiments.stage4 import LEDGER, ROOT, WEIGHTS, fold_windows

    entries = {row['id']: row for row in json.loads(LEDGER.read_text(encoding='utf8'),
                                                   parse_float=Decimal)['submissions']}
    current = entries['masked_p_v1_r_hybrid']
    assert current['online']['score'] - entries['v1_purchase_half']['online']['score'] == Decimal('.1083')
    assert hashlib.sha256((ROOT / current['csv_path']).read_bytes()).hexdigest() == current['csv_sha256']
    path = ROOT / 'results/metrics/stage52'
    baseline = pd.read_csv(path / 'fold_metrics.csv').set_index(['model', 'fold'])
    hybrid = pd.read_csv(path / 'hybrid_fold_metrics.csv').set_index('fold', verify_integrity=True)
    assert set(hybrid.index) == set(fold_windows())
    for target, parent in [('purchase', 'masked_equal_cal'), ('redeem', 'v1')]:
        for suffix in ('cliff', 'bias', 'bad_day'):
            field = f'{target}_{suffix}'
            pd.testing.assert_series_equal(hybrid[field], baseline.loc[parent].loc[hybrid.index, field])
    for overall, suffix in [('linear_cliff', 'linear_cliff'), ('weighted_mape', 'mape')]:
        np.testing.assert_allclose(hybrid[overall], hybrid[[f'purchase_{suffix}', f'redeem_{suffix}']] @ WEIGHTS,
                                   rtol=0, atol=1e-9)
