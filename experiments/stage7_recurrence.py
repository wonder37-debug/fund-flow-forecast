"""Test customer-specific monthly recurrence against a matched same-weekday placebo."""

import numpy as np
import pandas as pd

from experiments.stage4 import summarize_fold
from experiments.stage7 import ROOT, TARGETS, WINDOWS, shifted_windows
from experiments.stage7_accounts import OUT
from experiments.stage7_offsets import EXT, monday_windows, new_windows

CHANNELS = ['purchase_bank_amt', 'purchase_bal_amt', 'consume_amt', 'transfer_amt']


def schedules(tx, c, approximate=False):
    pos = tx.loc[tx[c] > 0, ['user_id', 'report_date', c]].copy()
    pos['month'] = pos.report_date.dt.to_period('M').astype('int64')
    pos['dom'] = pos.report_date.dt.day
    # Retain the most recent occurrence of each user/amount if that exact mark
    # appeared only once per month. This excludes frequent round-amount coincidences.
    pos['mark'] = np.rint(np.log(pos[c]) / np.log(1.15)).astype(int) if approximate else pos[c]
    keys = ['user_id', 'mark', 'month']
    single = pos.loc[~pos.duplicated(keys, keep=False)].copy()
    earlier = single[keys + ['dom']].copy()
    earlier['month'] += 1
    pairs = single.merge(earlier, on=keys, suffixes=('', '_old'), validate='one_to_one')
    pairs = pairs.loc[(pairs.dom - pairs.dom_old).abs() <= 2].copy()
    pairs['target'] = pairs.report_date + pd.DateOffset(months=1)
    # Eligibility needs a completed source month; assign marks only when known at the issue date.
    pairs['available'] = pairs.report_date.dt.to_period('M').dt.to_timestamp('M') + pd.Timedelta(days=1)
    pairs['month'] += 1
    pairs['id'] = np.arange(len(pairs))
    actual = pos.rename(columns={'report_date': 'observed'})
    matched = pairs.merge(actual[[*keys, 'observed']], on=keys, how='left')
    diff = (matched.observed - matched.target).dt.days
    # Control date stays in the target month and preserves the weekday.
    plus = matched.target + pd.Timedelta(days=7)
    shift = np.where(plus.dt.month == matched.target.dt.month, 7, -7)
    matched['hit'] = diff.abs().le(2)
    matched['placebo'] = (diff - shift).abs().le(2)
    flags = matched.groupby('id')[['hit', 'placebo']].max()
    pairs = pairs.join(flags, on='id')
    pairs['control'] = pairs.target + pd.to_timedelta(
        np.where((pairs.target + pd.Timedelta(days=7)).dt.month == pairs.target.dt.month, 7, -7), unit='D'
    )
    return pairs.rename(columns={c: 'amount'})[['target', 'available', 'control', 'amount', 'hit', 'placebo']]


def adjustment(events, start, dates):
    # An earlier month's realized marks are used only after the entire target month ended.
    bank = events[(events.target.dt.to_period('M') < start.to_period('M'))]
    rates = {}
    for c, hist in bank.groupby('channel'):
        rates[c] = np.average(hist.hit.astype(float) - hist.placebo.astype(float), weights=hist.amount)
    adjusted = np.zeros((len(dates), 2))
    eligible = events[events.available <= start]
    for c, group in eligible.groupby('channel'):
        effect = max(rates.get(c, 0), 0)
        target = int(c in CHANNELS[2:])
        # Spread the expected exact-mark mass over its five-day timing band.
        for name, sign in [('target', 1), ('control', -1)]:
            source = group.groupby(name).amount.sum()
            center = source.index
            count = sum(
                ((center + pd.Timedelta(days=k)).month == center.month).astype(float) for k in range(-2, 3)
            )
            for lag in range(-2, 3):
                shifted = center + pd.Timedelta(days=lag)
                valid = shifted.month == center.month
                mass = pd.Series((source.to_numpy() / count)[valid], index=shifted[valid])
                adjusted[:, target] += sign * effect * mass.reindex(dates, fill_value=0).to_numpy()
    return adjusted


def move_volume(base, delta, dates):
    # Keep a complete month's credits funded by the debits actually available.
    # For truncated months only debits and credits inside the issued horizon are observable.
    forecast = base + delta
    for month in dates.to_period('M').unique():
        mask = dates.to_period('M') == month
        for j in range(base.shape[1]):
            values = forecast[mask, j]
            missing = -values[values < 0].sum()
            if missing > 0:
                credits = np.maximum(delta[mask, j], 0)
                if credits.sum() > 0:
                    values -= credits * min(missing / credits.sum(), 1.0)
                forecast[mask, j] = np.maximum(values, 0)
    return forecast


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    tx = pd.read_parquet(
        ROOT / 'data/processed/transactions.parquet', columns=['user_id', 'report_date', *CHANNELS]
    )
    events = pd.concat(
        [
            schedules(tx, c, approx).assign(channel=c, variant=name)
            for c in CHANNELS
            for approx, name in [(False, 'exact'), (True, 'band')]
        ]
    )
    audit = []
    for (month, c, variant), g in events.groupby([events.target.dt.to_period('M'), 'channel', 'variant']):
        if month > pd.Period('2014-08', 'M'):
            continue
        month_rows = tx.report_date.dt.to_period('M') == month
        total = tx.loc[month_rows, c].sum()
        audit.append(
            {
                'month': str(month),
                'channel': c,
                'variant': variant,
                'templates': len(g),
                'available_mass': g.amount.sum() / total,
                'hit_rate': g.hit.mean(),
                'placebo_rate': g.placebo.mean(),
                'incremental_mass': ((g.hit.astype(int) - g.placebo) * g.amount).sum() / total,
            }
        )
    pd.DataFrame(audit).to_csv(OUT / 'recurrence_audit.csv', index=False)
    bases = pd.concat(
        [
            pd.read_csv(p, parse_dates=['date'])
            for p in [
                EXT.parent / 'baseline.csv',
                EXT.parent / 'shifted_baseline.csv',
                EXT / 'offset_baseline.csv',
                EXT / 'monday_baseline.csv',
            ]
        ]
    )
    truth = tx.groupby('report_date')[CHANNELS].sum()
    actual = pd.read_parquet(ROOT / 'data/processed/daily.parquet').set_index('report_date')
    np.testing.assert_array_equal(truth.consume_amt + truth.transfer_amt, actual.redeem)
    metrics, output = [], []
    for fold, (family, dates) in (WINDOWS | shifted_windows() | new_windows() | monday_windows()).items():
        base = (
            bases[bases.fold == fold].set_index('date', verify_integrity=True).loc[dates, TARGETS].to_numpy()
        )
        preds = {'hybrid': base}
        for variant, group in events.groupby('variant'):
            preds[variant] = move_volume(base, adjustment(group, dates[0], dates), dates)
        for name, pred in preds.items():
            output.append(pd.DataFrame(pred, index=dates, columns=TARGETS).assign(fold=fold, model=name))
            if family != 'deploy':
                metrics.append(
                    dict(
                        fold=fold,
                        family=family,
                        model=name,
                        **summarize_fold(actual.loc[dates, TARGETS].to_numpy(), pred),
                    )
                )
    pd.DataFrame(metrics).to_csv(OUT / 'recurrence_folds.csv', index=False)
    pd.concat(output).rename_axis('date').to_csv(OUT / 'recurrence_daily.csv')


if __name__ == '__main__':
    run()
