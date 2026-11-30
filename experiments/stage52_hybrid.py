"""Replay the frozen Stage 5.2 purchase policy paired with original V1 redemption."""
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage4 import ROOT, fold_windows, summarize_fold
from experiments.stage51 import optimum
from experiments.stage52 import columns, member_matrix, mature
from experiments.stage52_members import collect

OUTPUT = ROOT / 'results/metrics/stage52'


def replay(data):
    weights = pd.read_csv(OUTPUT / 'weights.csv')
    factors = weights.loc[weights.policy.eq('masked_equal') & weights.target.eq('purchase')].set_index(
        'fold', verify_integrity=True)
    reference = pd.read_csv(OUTPUT / 'fold_metrics.csv').set_index(['fold', 'model'], verify_integrity=True)
    monthly = data.loc[data.family.isin(['month', 'warm'])].set_index('date', verify_integrity=True)
    purchase = member_matrix(monthly, 'soft_masked')[:, 0].mean(axis=-1)
    ratios = (monthly.actual_purchase / purchase).to_frame()
    rows = []
    for fold, (family, dates) in fold_windows().items():
        frame = data.loc[data.fold.eq(fold)].set_index('date').sort_index()
        if not frame.index.equals(dates):
            raise ValueError(f'Missing or duplicate dates in {fold}')
        actual = frame[columns('actual')].to_numpy()
        past = mature(ratios, dates[0])
        n = len(past)
        factor = 1 + .5 * n / (n + 30) * (optimum(past.to_numpy(), 'exp')[0] - 1)
        np.testing.assert_allclose(factor, factors.at[fold, 'multiplier'], atol=5.1e-10, rtol=0)
        masked = member_matrix(frame, 'soft_masked').mean(axis=-1) * [factor, 1.]
        v1 = member_matrix(frame, 'minisofts').mean(axis=-1)
        hybrid = np.column_stack((masked[:, 0], v1[:, 1]))
        scores = summarize_fold(actual, hybrid)
        for i, (target, parent) in enumerate([('purchase', 'masked_equal_cal'), ('redeem', 'v1')]):
            for suffix in ('cliff', 'bad_day', 'bias'):
                key = f'{target}_{suffix}'
                np.testing.assert_allclose(scores[key], reference.at[(fold, parent), key], atol=1e-8, rtol=0)
            error = abs(hybrid[:, i] - actual[:, i]) / actual[:, i]
            scores[f'{target}_mape'] = error.mean()
            scores[f'{target}_linear_cliff'] = 300 * np.maximum(1 - error / .30, 0).mean()
        rows.append(dict(fold=fold, family=family, model='masked_p_v1_r_hybrid', **scores))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    replay(collect()).to_csv(OUTPUT / 'hybrid_fold_metrics.csv', index=False, float_format='%.9f')
