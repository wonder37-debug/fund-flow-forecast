"""Forecast the first material cash-out after funding a nearly empty wallet."""

import numpy as np
import pandas as pd

from experiments.stage4 import summarize_fold
from experiments.stage7 import ROOT, TARGETS, WINDOWS, OUT as BASE_DIR

OUT = ROOT / 'results/metrics/stage8'
MAX_AGE = 56


def spells(tx, first):
    tx = tx.sort_values(['user_id', 'report_date'])
    days = (tx.report_date - first).dt.days.to_numpy()
    records = []
    prior_user, entry, principal = None, -100, 0
    for user, day, previous, balance, deposit, transfer in zip(
        tx.user_id, days, tx.yBalance, tx.tBalance, tx.direct_purchase_amt, tx.transfer_amt
    ):
        if user != prior_user or day > entry + MAX_AGE:
            principal = 0
        prior_user = user
        if principal and day > entry and (transfer >= principal / 2 or balance < principal / 2):
            records[-1][1:3] = [day, min(transfer, principal)]
            records[-1][4] = True
            principal = 0
        if not principal and deposit >= 100000 and previous <= 0.1 * deposit and balance >= deposit / 2:
            entry, principal = day, deposit
            records.append([entry, entry + MAX_AGE, 0, principal, False])
    return np.asarray(records, dtype=float).reshape(-1, 5)


def age_classes(aged):
    ages = np.arange(MAX_AGE + 1)
    return np.digitize(ages, [4, 8, 15, 29]) if aged else np.zeros_like(ages)


def forecast(records, k, weekdays, horizon, aged):
    # Indexing realized exits is restricted to dates before k. Open spells use only
    # their original stake, date, and the fact that no qualifying exit occurred yet.
    entry, end, paid, stake, observed_exit = records.T
    groups = age_classes(aged)
    bank = np.zeros((groups.max() + 1, 7, 3))
    for age in range(1, MAX_AGE + 1):
        day = (entry + age).astype(int)
        keep = (day < k) & (day >= k - 112) & (day <= end)
        w = weekdays[day[keep]]
        finished = (end[keep] == day[keep]) & observed_exit[keep].astype(bool)
        for j, weights in enumerate([stake[keep], stake[keep] * finished, paid[keep] * finished]):
            bank[groups[age], :, j] += np.bincount(w, weights=weights, minlength=7)
    live = (entry < k) & (end >= k)
    mass = np.bincount((k - entry[live]).astype(int), weights=stake[live], minlength=MAX_AGE + 1)
    outputs = []
    for h in range(horizon):
        data = bank[groups, weekdays[k + h]]
        rates = np.divide(data[:, 1:], data[:, :1], out=np.zeros_like(data[:, 1:]), where=data[:, :1] > 0)
        outputs.append(mass @ rates[:, 1])
        mass = np.r_[0, (mass * (1 - rates[:, 0]))[:-1]]
    return np.array(outputs)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    daily = (
        pd.read_parquet(
            ROOT / 'data/processed/daily.parquet', filters=[('report_date', '<', pd.Timestamp('2014-09-01'))]
        )
        .set_index('report_date')
        .sort_index()
    )
    tx = pd.read_parquet(
        ROOT / 'data/processed/transactions.parquet',
        filters=[('report_date', '<', pd.Timestamp('2014-09-01'))],
        columns=['user_id', 'report_date', 'yBalance', 'tBalance', 'direct_purchase_amt', 'transfer_amt'],
    )
    first = daily.index.min()
    records = spells(tx, first)
    calendar = pd.date_range(first, '2014-09-30')
    base = pd.read_csv(BASE_DIR / 'baseline.csv', parse_dates=['date'])
    rows, metrics = [], []
    early = {
        f'early_{s:%Y-%m}': ('early', pd.date_range(s, s + pd.offsets.MonthEnd(0)))
        for s in pd.date_range('2013-11-01', '2014-04-01', freq='MS')
    }
    for fold, (family, dates) in (early | WINDOWS).items():
        k = (dates[0] - first).days
        plain, aged = [
            forecast(records, k, calendar.weekday.to_numpy(), len(dates), mode) for mode in (False, True)
        ]
        if family == 'early':
            hist = daily.loc[daily.index < dates[0], TARGETS].tail(28)
            parent = hist.groupby(hist.index.weekday).mean().loc[dates.weekday].to_numpy()
        else:
            parent = (
                base[base.fold == fold]
                .set_index('date', verify_integrity=True)
                .loc[dates, TARGETS]
                .to_numpy()
            )
        changed = parent.copy()
        changed[:, 1] = np.maximum(0, parent[:, 1] + aged - plain)
        live = (records[:, 0] < k) & (records[:, 1] >= k)
        actual = np.full(len(dates), np.nan)
        if family != 'deploy':
            exits = live & records[:, 4].astype(bool)
            rel = (records[exits, 1] - k).astype(int)
            actual = np.bincount(rel, weights=records[exits, 2], minlength=len(dates))[: len(dates)]
            for name, component, pred in [('pooled', plain, parent), ('age', aged, changed)]:
                metrics.append(
                    dict(
                        fold=fold,
                        family=family,
                        model=name,
                        spells=live.sum(),
                        stake=records[live, 3].sum(),
                        component_mae=np.abs(actual - component).mean(),
                        cashout_share=actual.sum() / daily.loc[dates, 'redeem'].sum(),
                        **summarize_fold(daily.loc[dates, TARGETS].to_numpy(), pred),
                    )
                )
        rows.append(
            pd.DataFrame(
                dict(
                    fold=fold,
                    date=dates,
                    purchase=parent[:, 0],
                    parent_redeem=parent[:, 1],
                    redeem=changed[:, 1],
                    pooled_cashout=plain,
                    aged_cashout=aged,
                    actual_cashout=actual,
                )
            )
        )
    pd.concat(rows).to_csv(OUT / 'holding_daily.csv', index=False)
    pd.DataFrame(metrics).to_csv(OUT / 'holding_folds.csv', index=False)


if __name__ == '__main__':
    run()
