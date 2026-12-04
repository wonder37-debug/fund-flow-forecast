"""Stage 7 matched, cutoff-scoped experiments on aggregate fund flows."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from experiments.stage4 import ROOT, SAMPLE, fold_windows, summarize_fold
from experiments.stage51 import optimum
from experiments.stage52 import member_matrix
from experiments.stage52_hybrid import replay
from experiments.stage52_members import collect
from src.features.calendar import build_calendar
from src.submission import SUBMISSION_DATES, write_submission

OUT = ROOT / 'results/metrics/stage7'
BASE = ROOT / 'results/submissions/stage52/masked_p_v1_r_hybrid.csv'
TARGETS = ['purchase', 'redeem']
WINDOWS = {**fold_windows(), 'september': ('deploy', SUBMISSION_DATES)}


def shifted_windows():
    return {f'shift_{start:%Y-%m-%d}': ('shift', pd.date_range(start, periods=30))
            for start in pd.date_range('2014-04-01', '2014-07-01', freq='MS') + pd.Timedelta(days=14)}


def purchase_ratios(members):
    months = members[members.family.isin(['warm', 'month'])].set_index('date', verify_integrity=True)
    return months.actual_purchase / member_matrix(months, 'soft_masked')[:, 0].mean(axis=-1)


def hybrid_values(frame, ratios, start):
    mature = ratios[ratios.index < start]
    scale = 1 + .5 * len(mature) / (len(mature) + 30) * (optimum(mature.to_numpy()[:, None], 'exp')[0] - 1)
    preds = member_matrix(frame, 'minisofts').mean(axis=-1)
    preds[:, 0] = member_matrix(frame, 'soft_masked')[:, 0].mean(axis=-1) * scale
    return preds


def freeze(members):
    replay(members)
    ratios = purchase_ratios(members)
    rows = []
    for fold, (family, dates) in WINDOWS.items():
        frame = members[members.fold.eq(fold)].set_index('date').loc[dates]
        preds = hybrid_values(frame, ratios, dates[0])
        if family == 'deploy':
            # Deployment must start from the actual submitted cents, including archive rounding.
            scored = pd.read_csv(BASE, header=None)
            np.testing.assert_array_equal(scored[0].astype(str), dates.strftime('%Y%m%d'))
            preds = scored.iloc[:, 1:].to_numpy()
        rows.append(pd.DataFrame(preds, index=dates, columns=TARGETS).assign(fold=fold))
    return pd.concat(rows).rename_axis('date').reset_index()


def calendar_design(cal):
    dates = cal.index
    weekday = np.eye(7)[dates.weekday]
    month_phase = 2 * np.pi * (dates.day - 1) / dates.days_in_month
    return np.column_stack([weekday, np.sin(month_phase), np.cos(month_phase),
                            dates.day <= 3, dates.days_in_month - dates.day < 3,
                            cal[['is_holiday', 'is_pre_holiday', 'is_post_holiday', 'is_makeup_workday']]])


def component_forecast(history, dates, calendar):
    # Estimate local levels and seasonal shape together, discounting older regimes.
    train = history.tail(112)
    cols = ['purchase', 'redeem', 'consume_amt', 'transfer_amt']
    weights = 2 ** (-(dates[0] - train.index).days.to_numpy() / 35)
    model = Ridge(alpha=2).fit(calendar_design(calendar.loc[train.index]),
                               np.log(train[cols]), sample_weight=weights)
    values = np.exp(model.predict(calendar_design(calendar.loc[dates])))
    return values[:, :2], values[:, 2:].sum(axis=1)


def cash_cycle(history, dates, calendar, business, separate_large=False):
    # Working-day positions are computed on whole calendar months (including holidays).
    axis = calendar.index
    work = calendar.is_workday.astype(int)
    by_month = work.groupby(axis.to_period('M'))
    forward = by_month.cumsum()
    reverse = by_month.transform('sum') - forward
    terms = [calendar_design(calendar), np.eye(31)[axis.day-1]]
    if business:
        terms.extend([np.eye(11)[forward.clip(upper=10)] * work.to_numpy()[:, None],
                      np.eye(6)[reverse.clip(upper=5)] * work.to_numpy()[:, None]])
    design = pd.DataFrame(np.column_stack(terms), index=axis)
    train = history.loc[max(pd.Timestamp('2014-01-01'), history.index[-1] - pd.Timedelta(days=167)):]
    weights = 2 ** (-(dates[0] - train.index).days.to_numpy() / 56)
    channels = ['purchase', 'consume_amt', 'transfer_amt']
    if separate_large:
        channels[-1:] = ['ordinary_transfer', 'excess_transfer']
    y = np.log1p(train[channels].to_numpy())
    # Two robust reweightings keep a single exceptional payday from becoming a monthly effect.
    predictions = []
    for target in y.T:
        w = weights.copy()
        for step in range(3):
            fit = Ridge(alpha=2).fit(design.loc[train.index], target, sample_weight=w)
            if step < 2:
                residual = np.abs(target - fit.predict(design.loc[train.index]))
                w = weights * np.minimum(1, .20 / np.maximum(residual, 1e-8))
        predictions.append(np.maximum(np.expm1(fit.predict(design.loc[dates])), 0))
    return np.column_stack((predictions[0], np.sum(predictions[1:], axis=0)))


def variants(history, dates, base, calendar, transformer):
    direct, parts = component_forecast(history, dates, calendar)
    split = np.column_stack((direct[:, 0], parts))
    forecasts = {'hybrid': base, 'calendar_direct': direct, 'calendar_split': split}
    for name, other in [('direct', direct), ('split', split), ('itransformer', transformer)]:
        forecasts[name + '_quarter'] = .75 * base + .25 * other
    # Separate monthly volume and the within-horizon shape in a matched intervention.
    for name, other in [('split', split), ('itransformer', transformer)]:
        relative_level = other.mean(axis=0) / base.mean(axis=0)
        forecasts[name + '_level'] = base * (.75 + .25 * relative_level)
        forecasts[name + '_shape'] = .75 * base + .25 * other / relative_level
    for name, business in [('monthday', False), ('workday', True)]:
        other = cash_cycle(history, dates, calendar, business)
        forecasts[name] = other
        forecasts[name + '_quarter'] = .75 * base + .25 * other
        forecasts[name + '_redeem'] = np.column_stack((base[:, 0], .75 * base[:, 1] + .25 * other[:, 1]))
    tail = cash_cycle(history, dates, calendar, False, separate_large=True)
    forecasts['separate_large_redeem'] = np.column_stack((base[:, 0], .75 * base[:, 1] + .25 * tail[:, 1]))
    return forecasts


def weekday_correction(baseline, history, dates):
    past = baseline[baseline.fold.str.startswith('month_') & baseline.date.lt(dates[0])]
    if past.empty:
        return np.ones((len(dates), 2))
    past = past.set_index('date', verify_integrity=True)
    ratios = np.log(history.loc[past.index, TARGETS] / past[TARGETS])
    # Center within each vintage using only its matured days.
    ratios -= ratios.groupby(past.fold).transform('median')
    groups = ratios.groupby(ratios.index.weekday)
    shrink = groups.size() / (groups.size() + 12)
    effect = groups.median().mul(shrink, axis=0).reindex(dates.weekday).fillna(0)
    return np.exp(effect.clip(-.12, .12).to_numpy())


def daily_transfers(transactions):
    per_account = transactions.groupby(['report_date', 'user_id']).transfer_amt.sum()
    return pd.DataFrame({'transfer_amt': per_account, 'ordinary_transfer': per_account.clip(upper=1_000_000)}).groupby(level='report_date').sum()


def run(baseline):
    history = pd.read_parquet(ROOT / 'data/processed/daily.parquet').set_index('report_date').sort_index()
    transactions = pd.read_parquet(ROOT / 'data/processed/transactions.parquet', columns=['report_date', 'user_id', 'transfer_amt'])
    sums = daily_transfers(transactions)
    np.testing.assert_array_equal(sums.loc[history.index, 'transfer_amt'], history.transfer_amt)
    history['ordinary_transfer'] = sums.ordinary_transfer
    history['excess_transfer'] = history.transfer_amt - history.ordinary_transfer
    calendar = build_calendar(history.index.min(), SUBMISSION_DATES[-1]).set_index('report_date')
    it = pd.read_csv(ROOT / 'results/metrics/itransformer/multiseed_daily_backtest.csv', parse_dates=['report_date'])
    it = it[it.seed.eq('seed_avg') & it.model.eq('a4_resid_periodic_nonorm_no_cross_target')]
    shifted = pd.read_csv(OUT / 'shifted_baseline.csv', parse_dates=['date'])
    baseline = pd.concat([baseline, shifted], ignore_index=True)
    seeds = pd.read_csv(OUT / 'shifted_seeds.csv', parse_dates=['report_date'])
    if (seeds.duplicated(['fold', 'report_date', 'model']).any()
            or set(seeds.model) != {42, 1024, 2024}
            or not seeds.groupby(['fold', 'report_date']).size().eq(3).all()):
        raise ValueError('Expected all three seeds at every shifted date')
    shifted_transformer = seeds.groupby(['fold', 'report_date'])[TARGETS].mean().reset_index()
    metrics, daily, bank, decisions = [], [], [], []
    windows = WINDOWS | shifted_windows()
    for fold, (family, dates) in sorted(windows.items(), key=lambda item: item[1][1][0]):
        base = baseline[baseline.fold.eq(fold)].set_index('date', verify_integrity=True).loc[dates, TARGETS].to_numpy()
        if family == 'deploy':
            external = pd.read_csv(ROOT / 'results/submissions/itransformer/best.csv', header=None)
            np.testing.assert_array_equal(external[0].astype(str), dates.strftime('%Y%m%d'))
            transformer = external.iloc[:, 1:].to_numpy()
        elif family == 'shift':
            transformer = shifted_transformer[shifted_transformer.fold.eq(fold)].set_index('report_date', verify_integrity=True).loc[dates, TARGETS].to_numpy()
        else:
            transformer = it[it.fold.eq(fold)].set_index('report_date', verify_integrity=True).loc[dates, TARGETS].to_numpy()
        predictions = variants(history.loc[history.index < dates[0]], dates, base, calendar, transformer)
        predictions['weekday'] = base * weekday_correction(baseline, history, dates)
        # Online estimate of whether the challenger reduces the previous vintages' errors.
        # With a 10% typical model disagreement, 30 pseudo-days favor retaining the incumbent.
        fraction = 0.
        if bank:
            seen = pd.concat(bank)
            seen = seen.loc[seen.index < dates[0]]
            difference = seen.workday / seen.hybrid - 1
            residual = (history.loc[seen.index, 'redeem'] / seen.hybrid - 1).clip(-.30, .30)
            fraction = np.clip((difference * residual).sum() / (.30 + difference.pow(2).sum()), 0, .5)
        challenger = predictions['workday'][:, 1]
        adaptive = base.copy()
        adaptive[:, 1] = base[:, 1] + fraction * (challenger - base[:, 1])
        predictions['adaptive_redeem'] = adaptive
        decisions.append(dict(fold=fold, redeem_fraction=fraction))
        if family == 'month':
            bank.append(pd.DataFrame({'hybrid': base[:, 1], 'workday': challenger}, index=dates))
        for name, pred in predictions.items():
            daily.append(pd.DataFrame(pred, index=dates, columns=TARGETS).assign(fold=fold, model=name))
            if family != 'deploy':
                truth = history.loc[dates, TARGETS].to_numpy()
                metrics.append(dict(fold=fold, family=family, model=name, **summarize_fold(truth, pred)))
    pd.DataFrame(decisions).to_csv(OUT / "online_weights.csv", index=False)
    metrics = pd.DataFrame(metrics)
    daily = pd.concat(daily).rename_axis('date').reset_index()
    metrics.to_csv(OUT / 'policy_fold_metrics.csv', index=False)
    daily.to_csv(OUT / 'daily.csv', index=False)
    summary = metrics.groupby(['model', 'family']).mean(numeric_only=True)
    summary.to_csv(OUT / 'policy_summary.csv')
    candidate = daily[daily.fold.eq('september') & daily.model.eq('monthday_redeem')]
    write_submission(candidate.rename(columns={'date': 'report_date'}),
                     ROOT / 'results/submissions/stage7/monthday_redeem.csv', SAMPLE)
    print(summary.iloc[:, :4].round(4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--members', type=Path, help='Stage 5.2 member cache')
    parser.add_argument('--retrain-baseline', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'baseline.csv'
    if args.members or args.retrain_baseline:
        members = pd.read_csv(args.members, parse_dates=['date']) if args.members else collect()
        freeze(members).to_csv(path, index=False)
    run(pd.read_csv(path, parse_dates=['date']))
