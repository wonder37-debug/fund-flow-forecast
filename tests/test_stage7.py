"""Check frozen per-fold scores and candidate bytes using released artifacts only."""
import hashlib
import json

import numpy as np
import pandas as pd

from experiments.stage4 import summarize_fold
from experiments.stage7 import BASE, OUT, ROOT, TARGETS, WINDOWS, shifted_windows


def test_stage7_fold_replay():
    daily = pd.read_csv(OUT / 'daily.csv', parse_dates=['date'])
    metrics = pd.read_csv(OUT / 'policy_fold_metrics.csv').set_index(['fold', 'model'], verify_integrity=True)
    history = pd.read_csv(ROOT / 'results/metrics/itransformer/multiseed_daily_backtest.csv')
    truth_cols = ['purchase_actual', 'redeem_actual']
    truth = pd.concat([history, pd.read_csv(OUT / 'shifted_seeds.csv')])[['report_date', *truth_cols]].drop_duplicates()
    truth = truth.set_index(pd.to_datetime(truth.report_date), verify_integrity=True)
    reference = pd.read_csv(ROOT / 'results/metrics/stage52/hybrid_fold_metrics.csv').set_index('fold')
    windows = WINDOWS | shifted_windows()
    for (fold, model), group in daily.groupby(['fold', 'model']):
        dates = windows[fold][1]
        np.testing.assert_array_equal(group.date.to_numpy(), dates.to_numpy())
        if fold == 'september':
            continue
        scores = summarize_fold(truth.loc[dates, truth_cols].to_numpy(), group[TARGETS].to_numpy())
        np.testing.assert_allclose(metrics.loc[(fold, model), list(scores)].astype(float), list(scores.values()), rtol=1e-9)
        if model == 'hybrid' and fold in reference.index:
            np.testing.assert_allclose(reference.loc[fold, list(scores)].astype(float), list(scores.values()), atol=1e-8)


def test_stage7_deployment_and_ledger():
    entries = json.loads((ROOT / 'results/submissions/online_submissions.json').read_text())['submissions']
    entry, = [row for row in entries if row['id'] == 'stage7_monthday_redeem']
    path = ROOT / entry['csv_path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['csv_sha256']
    candidate = pd.read_csv(path, header=None)
    anchor = pd.read_csv(BASE, header=None)
    np.testing.assert_array_equal(candidate[[0, 1]], anchor[[0, 1]])
    daily = pd.read_csv(OUT / 'daily.csv')
    september = daily[daily.fold.eq('september')]
    source = september[september.model.eq('monthday')].redeem.to_numpy()
    np.testing.assert_array_equal(candidate[2], np.floor(.75 * anchor[2] + .25 * source + .5))
