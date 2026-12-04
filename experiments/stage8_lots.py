"""Infer portfolio age distributions under two opposing lot-accounting conventions."""

from collections import deque

import numpy as np
import pandas as pd

from experiments.stage4 import summarize_fold
from experiments.stage7 import OUT as BASE_DIR, ROOT, TARGETS, WINDOWS, shifted_windows
from experiments.stage7_offsets import EXT, monday_windows, new_windows
from experiments.stage8_holding import OUT
from src.features.calendar import build_calendar


def ledger(tx, dates, youngest=False):
    tx = tx.sort_values(['user_id', 'report_date'])
    days = dates.get_indexer(tx.report_date)
    if min(days) < 0:
        raise ValueError('Transaction outside date grid')
    n = len(dates)
    paid = np.zeros((n, n))
    deposits = np.zeros(n)
    initial = short = 0
    prior = None
    lots = deque()
    for user, t, buy, sell, opening in zip(
        tx.user_id, days, tx.total_purchase_amt, tx.total_redeem_amt, tx.yBalance
    ):
        if user != prior:
            lots.clear()
            initial += opening
            buy += opening
            prior = user
        if buy:
            lots.append([t, buy])
            deposits[t] += buy
        while sell and lots:
            lot = lots[-1] if youngest else lots[0]
            volume = min(lot[1], sell)
            paid[t, lot[0]] += volume
            sell -= volume
            lot[1] -= volume
            if lot[1] == 0:
                if youngest:
                    lots.pop()
                else:
                    lots.popleft()
        if sell:
            paid[t, t] += sell
            deposits[t] += sell
            short += sell
    exposure = np.diag(deposits) + np.vstack([np.zeros(n), (np.diag(deposits) - paid).cumsum(axis=0)[:-1]])
    return exposure, paid, initial, short


def project(exposure, paid, dates, k, purchase, aged, stale_mix=False):
    edges = [1, 4, 8, 15, 29, 57, 113] if aged else []
    buckets = len(edges) + 1
    totals = np.zeros((7, buckets, 2))
    vintages = np.arange(exposure.shape[1])
    for t in range(max(k - 112, 0), k):
        group = np.digitize(t - vintages[: t + 1], edges)
        for j, matrix in enumerate([exposure, paid]):
            totals[dates[t].weekday(), :, j] += np.bincount(
                group, weights=matrix[t, : t + 1], minlength=buckets
            )
    rate = np.divide(totals[:, :, 1], totals[:, :, 0], out=np.zeros((7, buckets)), where=totals[:, :, 0] > 0)
    stock = np.zeros(k + len(purchase))
    stock[:k] = exposure[k - 1, :k] - paid[k - 1, :k]
    if stale_mix:
        prev = exposure[k - 29, : k - 28] - paid[k - 29, : k - 28]
        if prev.sum() <= 0:
            raise ValueError('Cannot normalize empty reference portfolio')
        stock[28:k] = prev * (stock.sum() / prev.sum())
        stock[:28] = 0
    preds = []
    for day, buy in enumerate(purchase, k):
        stock[day] = buy
        group = np.digitize(day - np.arange(day + 1), edges)
        cash = stock[: day + 1] * rate[dates[day].weekday(), group]
        preds.append(cash.sum())
        stock[: day + 1] -= cash
    return np.array(preds)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    tx = pd.read_parquet(
        ROOT / 'data/processed/transactions.parquet',
        filters=[('report_date', '<', pd.Timestamp('2014-09-01'))],
        columns=['report_date', 'user_id', 'yBalance', 'total_redeem_amt', 'total_purchase_amt'],
    )
    daily = pd.read_parquet(
        ROOT / 'data/processed/daily.parquet', filters=[('report_date', '<', pd.Timestamp('2014-09-01'))]
    ).set_index('report_date')
    dates = pd.date_range(daily.index.min(), '2014-09-30')
    if not daily.index.equals(dates[dates < pd.Timestamp('2014-09-01')]):
        raise ValueError('Calendar-aligned historical flows required')
    base = pd.concat(
        [
            pd.read_csv(path, parse_dates=['date'])
            for path in (
                BASE_DIR / 'baseline.csv',
                BASE_DIR / 'shifted_baseline.csv',
                EXT / 'monday_baseline.csv',
                EXT / 'offset_baseline.csv',
            )
        ]
    )
    cal = build_calendar(dates[0], dates[-1]).set_index('report_date')
    ordinary = ~cal[['is_holiday', 'is_pre_holiday', 'is_post_holiday', 'is_makeup_workday']].any(axis=1)
    logs, forecasts, audit = [], [], []
    for policy in ('FIFO', 'LIFO'):
        exposure, paid, initial, short = ledger(tx, daily.index, policy == 'LIFO')
        np.testing.assert_array_equal(paid.sum(axis=1), daily.redeem.to_numpy())
        audit.append(dict(policy=policy, initial=initial, shortfall=short, rows=len(tx)))
        early = {
            f'early_{s:%Y-%m}': ('early', pd.date_range(s, s + pd.offsets.MonthEnd(0)))
            for s in pd.date_range('2013-11-01', '2014-04-01', freq='MS')
        }
        for fold, (family, horizon) in (
            early | WINDOWS | shifted_windows() | monday_windows() | new_windows()
        ).items():
            k = dates.get_loc(horizon[0])
            if family == 'early':
                hist = daily.loc[daily.index < horizon[0], TARGETS].tail(28)
                parent = hist.groupby(hist.index.weekday).mean().loc[horizon.weekday].to_numpy()
            else:
                parent = base[base.fold == fold].set_index('date').loc[horizon, TARGETS].to_numpy()
            plain, aged = [project(exposure, paid, dates, k, parent[:, 0], flag) for flag in (False, True)]
            safe_flat = np.where(ordinary.loc[horizon], plain, parent[:, 1])
            stale = project(exposure, paid, dates, k, parent[:, 0], True, stale_mix=True)
            history = daily.redeem.loc[daily.index < horizon[0]].tail(112)
            weekday = history.groupby(history.index.weekday).mean().loc[horizon.weekday].to_numpy()
            for name, redeem in [
                ('parent', parent[:, 1]),
                ('flat', plain),
                ('ordinary_flat', safe_flat),
                ('age', aged),
                ('stale_mix', stale),
                ('ordinary_stale', np.where(ordinary.loc[horizon], stale, parent[:, 1])),
                ('weekday112', weekday),
                ('ordinary_age', np.where(ordinary.loc[horizon], aged, parent[:, 1])),
                ('increment', np.maximum(0, parent[:, 1] + aged - plain)),
            ]:
                pred = np.column_stack([parent[:, 0], redeem])
                forecasts.append(
                    pd.DataFrame(pred, index=horizon, columns=TARGETS).assign(
                        fold=fold, policy=policy, model=name
                    )
                )
                if family != 'deploy':
                    logs.append(
                        dict(
                            fold=fold,
                            family=family,
                            policy=policy,
                            model=name,
                            **summarize_fold(daily.loc[horizon, TARGETS].to_numpy(), pred),
                        )
                    )
    pd.DataFrame(audit).to_csv(OUT / 'lot_audit.csv', index=False)
    pd.concat(forecasts).rename_axis('date').to_csv(OUT / 'lot_daily.csv')
    pd.DataFrame(logs).to_csv(OUT / 'lot_folds.csv', index=False)


if __name__ == '__main__':
    run()
