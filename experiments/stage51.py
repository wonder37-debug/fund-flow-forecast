"""Score-aware post-calibration on real, cutoff-scoped Gemini forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage35_diagnostics import sha256
from experiments.stage35_ensemble import DEFAULT_ARCHIVE
from experiments.stage4 import LEDGER, SAMPLE, _read_anchor, cliff_points, fold_windows, summarize_fold
from src.features.calendar import build_calendar
from src.models.baselines import DATE_COLUMN, TARGET_COLUMNS
from src.submission import SUBMISSION_DATES, write_submission

STAGE4 = 'mixed_base_lgbm_leaf12'
STAGE4_CACHE_SHA256 = '9bb74141b7cfa6aa9daa7afbf775123d93bb72f6b2195a4c227ab30fca835c23'
STAGE35_CACHE_SHA256 = 'e65ac1aac717beb63c99d3655fa9382322047bcf40e463ec5015773a1a0551f4'
ACTUAL = [f'{t}_actual' for t in TARGET_COLUMNS]
PRED = [f'{t}_prediction' for t in TARGET_COLUMNS]
GRID = 1 + np.arange(-40, 41) / 400
METHODS = ('median', 'exp', 'linear', 'exp_day_type', 'exp_unshrunk', 'exp_purchase', 'exp_redeem', 'purchase_half', 'purchase_no_april')


def checked_fold(frame, dates):
    subset = frame.set_index(DATE_COLUMN).sort_index()
    if not subset.index.equals(dates):
        raise ValueError('Missing or duplicated forecast dates')
    amounts = subset[ACTUAL + PRED].to_numpy()
    if not np.isfinite(amounts).all() or (amounts <= 0).any():
        raise ValueError('Residual ratios require positive, finite amounts')
    return subset


def load_folds(stage4, stage35):
    for path, expected in ((stage4, STAGE4_CACHE_SHA256), (stage35, STAGE35_CACHE_SHA256)):
        digest = sha256(Path(path))
        if digest != expected:
            raise ValueError(f'Backtest cache SHA256 mismatch for {path}: expected {expected}, got {digest}')
    data = pd.read_csv(stage4, parse_dates=[DATE_COLUMN])
    warm = pd.read_csv(stage35, parse_dates=[DATE_COLUMN, 'cutoff'])
    warm = warm.loc[warm.model.eq('gemini_v1_original') & warm.fold.eq('2014-04-01_selection')]
    if not warm.cutoff.eq(pd.Timestamp('2014-03-31')).all():
        raise ValueError('Unexpected April forecast origin')
    warm = warm.rename(columns={f'{t}_predicted': p for t, p in zip(TARGET_COLUMNS, PRED)})
    history = [checked_fold(warm, pd.date_range('2014-04-01', '2014-04-30'))]
    folds = {}
    for name, (family, dates) in fold_windows().items():
        models = {m: checked_fold(data.loc[data.fold.eq(name) & data.model.eq(m)], dates)
                  for m in ('v1', STAGE4)}
        if not models['v1'][ACTUAL].equals(models[STAGE4][ACTUAL]):
            raise ValueError(f'Control actuals differ in {name}')
        folds[name] = family, models
        if family == 'month':
            history.append(models['v1'])
    bank = pd.concat(history, verify_integrity=True)
    for name, (_, models) in folds.items():
        if not np.array_equal(models['v1'][ACTUAL], bank.loc[models['v1'].index, ACTUAL]):
            raise ValueError(f'Month and rolling window actuals differ in {name}')
    return folds, bank


def optimum(ratios, objective):
    if objective == 'median':
        return np.clip(np.median(ratios, axis=0), GRID.min(), GRID.max())
    error = np.abs(GRID[:, None, None] / ratios[None, :, :] - 1)
    if objective == 'linear':
        points = 10 * np.maximum(1 - error / .30, 0)
    elif objective == 'exp':
        points = cliff_points(error)
    else:
        raise ValueError(f'Unknown objective {objective}')
    # On a flat maximum prefer the smallest intervention.
    order = np.argsort(np.abs(GRID - 1), kind='stable')
    return GRID[order[points.mean(axis=1)[order].argmax(axis=0)]]


def mature_history(bank, start, method):
    mature = bank.loc[bank.index < start]
    return mature.loc['2014-05-01':] if method == 'purchase_no_april' else mature


def multipliers(bank, dates, workday, method):
    if method not in METHODS or not bank.index.is_unique:
        raise ValueError('Expected a known method and one residual per target date')
    mature = mature_history(bank, dates[0], method)
    ratios = mature[ACTUAL].to_numpy() / mature[PRED].to_numpy()
    if not len(ratios):
        return np.ones((len(dates), 2))
    objective = method if method in ('median', 'linear') else 'exp'
    fitted = optimum(ratios, objective)
    weight = 1 if method == 'exp_unshrunk' else len(ratios) / (len(ratios) + 30)
    pooled = 1 + weight * (fitted - 1)
    factors = np.tile(pooled, (len(dates), 1))
    if method == 'exp_day_type':
        for kind in (True, False):
            group = ratios[workday.loc[mature.index].eq(kind)]
            if len(group):
                shrink = len(group) / (len(group) + 30)
                factors[workday.loc[dates].eq(kind)] = pooled + shrink * (optimum(group, objective) - pooled)
    if method == 'purchase_half':
        factors = 1 + .5 * (factors - 1)
    if method in ('exp_purchase', 'purchase_half', 'purchase_no_april'):
        factors[:, 1] = 1
    if method == 'exp_redeem':
        factors[:, 0] = 1
    return factors


def write_candidate(bank, workday, destination):
    entries = json.loads(LEDGER.read_text(encoding='utf-8'))['submissions']
    entry = next(row for row in entries if row['id'] == 'gemini_v1')
    path = DEFAULT_ARCHIVE.joinpath(*Path(entry['csv_path']).parts[1:])
    if sha256(path) != entry['csv_sha256']:
        raise ValueError('Scored V1 anchor hash mismatch')
    factors = multipliers(bank, SUBMISSION_DATES, workday, 'purchase_half')
    forecast = pd.DataFrame(_read_anchor(path) * factors, columns=TARGET_COLUMNS)
    forecast[DATE_COLUMN] = SUBMISSION_DATES
    write_submission(forecast, destination, SAMPLE)
    print(f'September multiplier {factors[0]}, CSV SHA256 {sha256(destination)}')


def run(stage4, stage35, output, submission=None):
    folds, bank = load_folds(stage4, stage35)
    workday = build_calendar(bank.index.min(), SUBMISSION_DATES[-1]).set_index(DATE_COLUMN).is_workday
    rows = []
    for name, (family, models) in folds.items():
        v1 = models['v1']
        actual = v1[ACTUAL].to_numpy()
        predictions = {m: df[PRED].to_numpy() for m, df in models.items()}
        for method in METHODS:
            predictions[method] = predictions['v1'] * multipliers(bank, v1.index, workday, method)
        for method, prediction in predictions.items():
            rows.append(dict(fold=name, family=family, model=method,
                             mature_days=len(mature_history(bank, v1.index[0], method)) if method in METHODS else 0,
                             **summarize_fold(actual, prediction)))
    if submission is not None:
        write_candidate(bank, workday, submission)
    scores = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / 'fold_metrics.csv', index=False, float_format='%.9f')
    print(scores.groupby(['family', 'model'])[[
        'cliff', 'linear_cliff', 'weighted_mape', 'bad_day_rate', 'purchase_bias', 'redeem_bias'
    ]].mean().round(4).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage4', type=Path, default=Path('data/cache/stage4/final/daily_backtest.csv'))
    parser.add_argument('--stage35', type=Path, default=Path('data/cache/stage35/formal-final/daily_predictions.csv'))
    parser.add_argument('--output', type=Path, default=Path('results/metrics/stage51'))
    parser.add_argument('--submission', type=Path, help='Write the selected September candidate locally')
    args = parser.parse_args()
    run(args.stage4, args.stage35, args.output, args.submission)
