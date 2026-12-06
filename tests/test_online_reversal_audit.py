import hashlib
import json
from decimal import Decimal

import numpy as np
import pandas as pd

from experiments.online_reversal_audit import CFG, OUT, ROOT, COMPONENTS, event_pairs
from experiments.chuanyu_transfer_selection import export_candidate, load_predictions


def test_scored_controls_and_theoretical_gen1_have_the_archived_columns(tmp_path):
    ledger = json.loads((ROOT / 'results/submissions/online_submissions.json').read_text(encoding='utf-8'))
    ids = {r['id']: r for r in ledger['submissions']}
    def read(id):
        record = ids[id]
        path = ROOT / record['csv_path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record['csv_sha256']
        return pd.read_csv(path, header=None, dtype=str)
    inference, = (r for r in ledger['derived_scores_without_submission'] if r['id'].startswith('gen1_'))
    champ = read(inference['reference_submission_id'])
    ctrl1, ctrl2, tree = (read(id) for id in ('ctrl1_p_only_ridge5P_s52R','ctrl2_r_only_chP_gen1R','purchase_LightGBM_clean_w25'))
    assert inference['id'] not in ids and inference['status'] == 'not_submitted'
    gen_file = ROOT / inference['csv_path']
    assert hashlib.sha256(gen_file.read_bytes()).hexdigest() == inference['csv_sha256']
    gen = pd.read_csv(gen_file, header=None, dtype=str)
    for frame in (ctrl1, ctrl2, tree, gen):
        pd.testing.assert_series_equal(frame[0], champ[0])
    pd.testing.assert_series_equal(ctrl1[2].map(Decimal), champ[2].map(Decimal))
    pd.testing.assert_series_equal(ctrl2[1], champ[1])
    pd.testing.assert_series_equal(tree[2], champ[2])
    pd.testing.assert_series_equal(gen[1], ctrl1[1])
    pd.testing.assert_series_equal(gen[2], ctrl2[2])
    def score(id):
        return Decimal(str(ids[id]['online']['score']))
    assert score(inference['purchase_source']) == Decimal('149.6935')
    assert score(inference['redeem_source']) == Decimal('150.2156')
    assert score(inference['purchase_source']) + score(inference['redeem_source']) - score(inference['reference_submission_id']) == Decimal(str(inference['theoretical_score']))
    _, predictions = load_predictions()
    rebuilt = export_candidate(predictions, 'purchase', 'LightGBM', 'clean', .75, tmp_path)
    assert rebuilt['online_score'] == float(score('purchase_LightGBM_clean_w25')) == 148.4489
    assert rebuilt['sha256'] == ids['purchase_LightGBM_clean_w25']['csv_sha256']


def test_additive_attribution_and_forward_dates():
    daily = pd.read_csv(OUT/'daily.csv')
    np.testing.assert_allclose(daily.level_effect + daily.shape_effect, daily.weighted_delta, atol=1e-10)
    unique = daily.query("panel in ['cold_april','offset23'] and method=='Ctrl1'")
    assert unique.date.nunique() == len(unique) == 120
    assert daily.date.max() == CFG['history_end']
    forward = pd.read_csv(OUT/'forward_signs.csv')
    assert (forward.latest_history < forward.start).all()
    for row in forward.itertuples():
        past = daily.query('method == @row.method and panel == @row.panel').groupby('fold').agg(
            end=('date','max'), delta=('weighted_delta','mean'))
        mature = past.loc[past.end < row.start]
        assert len(mature) == row.completed
        np.testing.assert_allclose(mature.delta.mean(), row.prior_mean_delta)


def test_event_references_are_fixed_before_episode_and_channels_add_up():
    dates = pd.date_range('2013-07-01', '2013-10-15')
    data = pd.DataFrame({c: np.arange(len(dates))+11.0 for cs in COMPONENTS.values() for c in cs},index=dates)
    for target, channels in COMPONENTS.items():
        data[target] = data[channels].sum(axis=1)
    original = event_pairs(data)
    changed = data.copy()
    changed.loc['2013-10-01':] *= 2
    after = event_pairs(changed)
    def holiday(frame):
        return frame.query("episode == '2013-10-01' and kind == 'holiday' and channel == target")
    np.testing.assert_allclose(holiday(after).departure, 2*holiday(original).departure + 1)
    np.testing.assert_allclose(holiday(after).placebo_departure, holiday(original).placebo_departure)
    real = pd.read_csv(OUT/'event_days.csv')
    totals = real.query('channel == target').set_index(['date','target']).paired_departure
    parts = real.query('channel != target').groupby(['date','target']).paired_departure.sum()
    np.testing.assert_allclose(parts, totals.sort_index(), atol=1e-10)
