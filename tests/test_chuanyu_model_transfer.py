import hashlib
import json

import numpy as np
import pandas as pd

from experiments.chuanyu_model_transfer import CHAMP, CONFIG, OUT, SUB, WINDOWS, feature_columns, features
from experiments.chuanyu_transfer_selection import load_predictions
from experiments.stage4 import summarize_fold


def test_all_feature_sets_are_invariant_to_future_observations():
    rng = np.random.default_rng(19)
    dates = pd.date_range('2013-12-01', '2014-05-31')
    history = pd.DataFrame({'report_date': dates})
    for col in ['purchase', 'redeem', 'purchase_bank_amt', 'transfer_amt', 'observed_users', 'redeem_users',
                'mfd_7daily_yield', 'Interest_O_N']:
        history[col] = rng.uniform(100, 500, len(dates))
    history['total_purchase_amt'] = history.purchase
    history['total_redeem_amt'] = history.redeem
    horizon = pd.date_range('2014-05-01', periods=31)
    altered = history.copy()
    altered.loc[altered.report_date >= horizon[0], history.columns[1:]] *= 50
    pd.testing.assert_frame_equal(features(history, horizon), features(altered, horizon))
    assert len(feature_columns('purchase', 'original')) == 24
    assert len(feature_columns('redeem', 'original')) == 19


def test_complete_panel_and_ols_reproduction():
    controls, predictions = load_predictions()
    expected = {(fold, str(d.date()), target) for fold, (_, dates) in WINDOWS.items()
                for d in dates for target in ['purchase', 'redeem']}
    assert set(controls[['fold', 'date', 'target']].itertuples(index=False, name=None)) == expected
    assert len(predictions) == len(expected) * len(CONFIG['model_params']) * len(CONFIG['feature_sets'])
    assert controls.actual.isna().equals(controls.fold.eq('september'))
    np.testing.assert_allclose(controls.local_ols, controls.original_ols, atol=1e-5, rtol=0)


def test_candidate_against_champion_bytes_and_independent_fold_score():
    controls, predictions = load_predictions()
    meta, = json.loads((OUT / 'candidates.json').read_text())
    assert meta['online_score'] == 148.4489
    assert hashlib.sha256(CHAMP.read_bytes()).hexdigest() == CONFIG['champion_sha256']
    path = SUB / meta['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['sha256']
    target = meta['target']
    weight = meta['anchor_weight']
    part = predictions[(predictions.model == meta['model']) & (predictions.features == meta['features'])
                       & (predictions.target == target)].copy()
    part['candidate'] = weight * part.anchor + (1 - weight) * part.prediction
    exported = pd.read_csv(path, header=None, dtype=str)
    archived = pd.read_csv(CHAMP, header=None, dtype=str)
    assert target == 'purchase'
    pd.testing.assert_frame_equal(exported[[0, 2]], archived[[0, 2]])
    np.testing.assert_allclose(exported[1].astype(float), part.query("fold == 'september'").candidate, atol=1e-5, rtol=0)
    metrics = pd.read_csv(OUT / 'fold_metrics.csv')
    m = metrics[(metrics.model == meta['model']) & (metrics.features == meta['features'])
                & (metrics.target == target) & (metrics.anchor_weight == weight)].set_index('fold')
    for fold, g in part[part.fold != 'september'].groupby('fold'):
        other = controls[(controls.target == 'redeem') & (controls.fold == fold)].set_index('date').loc[g.date]
        actual = np.column_stack([g.actual, other.actual])
        base = np.column_stack([g.anchor, other.anchor])
        pred = np.column_stack([g.candidate, other.anchor])
        gain = summarize_fold(actual, pred)['cliff'] - summarize_fold(actual, base)['cliff']
        np.testing.assert_allclose(gain, 0.45 * m.loc[fold, 'delta'], atol=1e-9)
