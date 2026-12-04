"""Measure cross-account common movements and score account forecasts by natural month."""

import numpy as np
import pandas as pd

from experiments.stage4 import summarize_fold
from experiments.stage7 import OUT as STAGE7
from experiments.stage7 import ROOT, TARGETS
from experiments.stage7_accounts import CHANNELS, OUT
from src.features.calendar import build_calendar


def shared_movements(tx):
    ids, accounts = pd.factorize(tx.user_id, sort=True)
    dates = pd.date_range(tx.report_date.min(), tx.report_date.max())
    days = dates.get_indexer(tx.report_date)
    cal = build_calendar(dates.min(), dates.max()).set_index('report_date')
    metrics = []
    for seed in range(10):
        random = np.random.default_rng(seed)
        side = np.zeros(len(accounts), dtype=int)
        side[random.permutation(len(accounts))[: len(accounts) // 2]] = 1
        for channel in CHANNELS:
            sums = np.bincount(2 * days + side[ids], weights=tx[channel], minlength=2 * len(dates))
            panel = pd.DataFrame(sums.reshape(-1, 2), index=dates)
            typical = panel.groupby(panel.index.weekday).transform(lambda s: s.shift().rolling(6).median())
            error = np.log(panel.where(panel > 0) / typical.where(typical > 0)).loc['2014-05':'2014-08']
            error = error[np.isfinite(error).all(axis=1)]
            for subset in ('all', 'ordinary'):
                mask = ~cal.is_holiday & ~cal.is_makeup_workday
                e = error if subset == 'all' else error[mask.loc[error.index]]
                metrics.append(
                    {
                        'seed': seed,
                        'channel': channel,
                        'subset': subset,
                        'days': len(e),
                        'correlation': e[0].corr(e[1]) if len(e) >= 2 and e.nunique().min() > 1 else np.nan,
                        'same_sign': (np.sign(e[0]) == np.sign(e[1])).mean() if len(e) >= 2 else np.nan,
                    }
                )
    return pd.DataFrame(metrics)


def score_accounts(daily):
    logs = []
    frames = [
        pd.read_csv(OUT / f'{name}_daily.csv', parse_dates=['date', 'origin'])
        for name in ['account', 'direct']
    ]
    parent = pd.read_csv(STAGE7 / 'baseline.csv', parse_dates=['date'])
    parent = parent[parent.fold.str.startswith('month_')].copy()
    parent['origin'] = parent.date.dt.to_period('M').dt.to_timestamp()
    frames.append(parent.assign(model='hybrid'))
    for (start, model), g in pd.concat(frames).groupby(['origin', 'model']):
        end = start + pd.offsets.MonthEnd(0)
        if end <= daily.index.max() and start < pd.Timestamp('2014-09-01'):
            expected = pd.date_range(start,end)
            if not pd.DatetimeIndex(g.date).sort_values().equals(expected):
                raise ValueError(f'Incomplete month or duplicate dates: {start}, {model}')
            logs.append(
                dict(
                    origin=start,
                    model=model,
                    **summarize_fold(daily.loc[g.date, TARGETS].to_numpy(), g[TARGETS].to_numpy()),
                )
            )
    return pd.DataFrame(logs)


def run():
    daily = pd.read_parquet(ROOT / 'data/processed/daily.parquet').set_index('report_date')
    tx = pd.read_parquet(
        ROOT / 'data/processed/transactions.parquet', columns=['user_id', 'report_date', *CHANNELS]
    )
    OUT.mkdir(parents=True, exist_ok=True)
    shared_movements(tx).to_csv(OUT / 'account_split.csv', index=False)
    score_accounts(daily).to_csv(OUT / 'account_folds.csv', index=False)


if __name__ == '__main__':
    run()
