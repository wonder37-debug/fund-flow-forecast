"""Compare target-specific blends, the two-output decoder, and prequential calibration."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage4 import SAMPLE, cliff_points, summarize_fold
from experiments.stage51 import optimum
from experiments.stage52_members import MEMBERS, collect
from src.models.baselines import DATE_COLUMN, TARGET_COLUMNS
from src.submission import write_submission

EQUAL = np.full(4, .25)
SIMPLEX = np.array([w for w in product(range(5), repeat=4) if sum(w) == 4]) / 4
PRESETS = np.array([EQUAL, [.375, .375, .125, .125], [.125, .125, .375, .375]])
POLICIES = {
    'v1': ('minisofts', 'equal'), 'preset': ('minisofts', 'preset'),
    'mape_shrink': ('minisofts', 'mape'), 'score_full': ('minisofts', 'full'),
    'score_shrink': ('minisofts', 'score'), 'masked_equal': ('soft_masked', 'equal'),
    'periodic_equal': ('periodic_calendar', 'equal'), 'periodic_control': ('periodic_masked', 'equal'),
    'periodic_score': ('periodic_calendar', 'score'),
    'calendar_equal': ('soft_calendar', 'equal'), 'calendar_score': ('soft_calendar', 'score'),
}
CALIBRATE = ('v1', 'masked_equal', 'periodic_control', 'score_shrink', 'calendar_equal', 'calendar_score', 'periodic_equal', 'periodic_score')


def columns(name):
    return [f'{name}_{t}' for t in TARGET_COLUMNS]


def member_matrix(frame, soft):
    return np.stack([frame[columns(m)].to_numpy() for m in (*MEMBERS[:3], soft)], axis=-1)


def fit_weights(history, soft, rule):
    if not len(history) or rule == 'equal':
        return np.tile(EQUAL, (2, 1))
    matrix = member_matrix(history, soft)
    truth = history[columns('actual')].to_numpy()
    grid = PRESETS if rule == 'preset' else SIMPLEX
    grid = grid[np.argsort(np.square(grid - EQUAL).sum(axis=1), kind='stable')]
    error = np.abs(matrix @ grid.T / truth[..., None] - 1)
    objective = -error if rule == 'mape' else cliff_points(error)
    fitted = grid[objective.mean(axis=0).argmax(axis=1)]
    share = 1 if rule in ('full', 'preset') else .5 * len(history) / (len(history) + 30)
    return EQUAL + share * (fitted - EQUAL)


def mature(bank, start):
    history = bank.loc[bank.index < start]
    if not history.index.is_unique:
        raise ValueError('Duplicated monthly residual dates')
    return history


def evaluate(data):
    monthly = data.loc[data.family.isin(['month', 'warm'])].set_index('date', verify_integrity=True)
    deployed = {k: [] for k in CALIBRATE}
    metrics, decisions, september = [], [], {}
    for fold, group in sorted(data.groupby('fold'), key=lambda item: item[1].date.min()):
        frame = group.set_index('date').sort_index()
        family = frame.family.iat[0]
        start = frame.index.min()
        history = mature(monthly, start)
        predictions = {name: frame[columns(name)].to_numpy() for name in (*MEMBERS, 'soft_calendar', 'soft_masked', 'periodic_calendar', 'periodic_masked')}
        actual = frame[columns('actual')].to_numpy()
        for name, (soft, rule) in POLICIES.items():
            weights = fit_weights(history, soft, rule)
            pred = (member_matrix(frame, soft) * weights).sum(axis=-1)
            predictions[name] = pred
            factor = 1.
            if name in CALIBRATE:
                if deployed[name]:
                    ratios = mature(pd.concat(deployed[name]), start)
                    n = len(ratios)
                    if n:
                        factor += .5 * n / (n + 30) * (optimum(ratios.to_numpy(), 'exp')[0] - 1)
                predictions[name + '_cal'] = pred * [factor, 1.]
                if family in ('month', 'warm'):
                    deployed[name].append(pd.DataFrame(actual[:, :1] / pred[:, :1], index=frame.index))
            for t, target in enumerate(TARGET_COLUMNS):
                decisions.append(dict(fold=fold, policy=name, target=target, history_days=len(history),
                                      multiplier=factor if t == 0 else 1., **dict(zip((*MEMBERS[:3], soft), weights[t]))))
        if family == 'deploy':
            september = {name: pd.DataFrame(pred, columns=TARGET_COLUMNS).assign(**{DATE_COLUMN: frame.index})
                         for name, pred in predictions.items()}
        elif family != 'warm':
            for name, pred in predictions.items():
                metrics.append(dict(fold=fold, family=family, model=name, **summarize_fold(actual, pred)))
    return pd.DataFrame(metrics), pd.DataFrame(decisions), september


def release(metrics):
    # Inspect improvements in both proxies, tail errors and recent deployment stability.
    names = ('score_shrink', 'calendar_equal', 'calendar_score', 'score_shrink_cal',
             'calendar_equal_cal', 'calendar_score_cal', 'preset', 'mape_shrink',
             'periodic_equal', 'periodic_score', 'periodic_equal_cal', 'periodic_score_cal',
             'masked_equal', 'masked_equal_cal', 'periodic_control', 'periodic_control_cal')
    reference = metrics.loc[metrics.model.eq('v1_cal')].set_index('fold')
    ranks = {}
    for name in names:
        candidate = metrics.loc[metrics.model.eq(name)].set_index('fold').loc[reference.index]
        delta = candidate[['cliff', 'linear_cliff', 'bad_day_rate']] - reference[['cliff', 'linear_cliff', 'bad_day_rate']]
        means = delta.groupby(reference.family).mean()
        months = delta.loc[reference.family.eq('month'), 'cliff'].sort_index()
        recent = delta.loc[reference.family.eq('weekly'), 'cliff'].sort_index().tail(2)
        if ((means[['cliff', 'linear_cliff']] > 0).all().all() and (means.bad_day_rate <= 0).all()
                and (months > 0).sum() >= 3 and months.iloc[-1] >= 0 and recent.mean() > 0):
            ranks[name] = means.cliff.min()
    return max(ranks, key=ranks.get) if ranks else None


def report(data, output):
    metrics, decisions, forecasts = evaluate(data)
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / 'fold_metrics.csv', index=False, float_format='%.9f')
    decisions.to_csv(output / 'weights.csv', index=False, float_format='%.9f')
    rows = []
    months = data.loc[data.family.eq('month')]
    for target in TARGET_COLUMNS:
        names = [*MEMBERS, 'soft_calendar', 'soft_masked', 'periodic_calendar', 'periodic_masked']
        errors = months[[f'{k}_{target}' for k in names]].div(months['actual_' + target], axis=0) - 1
        errors.columns = names
        corr = errors.corr()
        for i, first in enumerate(names):
            for second in names[i+1:]:
                rows.append(dict(target=target, first=first, second=second, correlation=corr.loc[first, second]))
    pd.DataFrame(rows).to_csv(output / 'error_correlations.csv', index=False, float_format='%.6f')
    selected = release(metrics)
    if selected:
        write_submission(forecasts[selected], output / f'{selected}.csv', SAMPLE)
    print('Selected:', selected)
    print(metrics.groupby(['model', 'family']).cliff.mean().unstack().round(2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/cache/stage52'))
    args = parser.parse_args()
    report(collect(), args.output)
