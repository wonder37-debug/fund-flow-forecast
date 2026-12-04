"""Forecast account-level 28-day channel amounts with strictly matured training snapshots."""

import argparse

import numpy as np
import pandas as pd

from experiments.stage7 import ROOT
from src.features.calendar import build_calendar
from src.models.chronos2 import periodic_median_base
from src.submission import SUBMISSION_DATES

OUT = ROOT / 'results/metrics/stage7/reassessment'
CHANNELS = ['total_purchase_amt', 'consume_amt', 'transfer_amt']
EXTRA_FLOWS = ['purchase_bank_amt', 'purchase_bal_amt', 'tftocard_amt', 'tftobal_amt']
ORIGINS = pd.date_range('2013-12-01', SUBMISSION_DATES[0], freq='MS')


def load_data():
    tx = pd.read_parquet(
        ROOT / 'data/processed/transactions.parquet',
        columns=[
            'report_date',
            'user_id',
            'tBalance',
            'sex',
            'city',
            'direct_purchase_amt',
            *CHANNELS,
            *EXTRA_FLOWS,
        ],
    )
    return tx.sort_values('report_date').set_index('report_date')


def snapshot(tx, daily, start, direct=False):
    history = tx.loc[: start - pd.Timedelta(days=1)]
    users = history.groupby('user_id', sort=True)
    recent = history.loc[start - pd.Timedelta(days=84) :]
    latest = users[['tBalance', 'sex', 'city']].last()
    x = pd.DataFrame(index=latest.index)
    x['balance'] = np.log1p(latest.tBalance)
    # Encode anonymous city codes as indicators without imposing an order.
    x['sex'] = latest.sex
    x = x.join(pd.get_dummies(latest.city, prefix='city', dtype=float))
    lagged = daily.loc[: start - pd.Timedelta(days=1)]
    for c in ['mfd_7daily_yield', 'Interest_1_W']:
        x[c] = lagged[c].dropna().iloc[-1]
    scales = []
    for c in CHANNELS:
        events = recent[recent[c] > 0]
        active = events.loc[events.direct_purchase_amt > 0] if direct and c == CHANNELS[0] else events
        last = active.reset_index().groupby('user_id').report_date.max()
        x['recency_' + c] = (start - last).dt.days.reindex(x.index).fillna(85)
        for days in (14, 84):
            g = events.loc[start - pd.Timedelta(days=days) :].groupby('user_id')[c]
            volume = g.sum().reindex(x.index, fill_value=0)
            x[f'sum{days}_{c}'] = np.log1p(volume)
            counts = active.loc[start - pd.Timedelta(days=days) :].groupby('user_id').size()
            x[f'count{days}_{c}'] = counts.reindex(x.index, fill_value=0)
        # Prior exposure in cents prevents division by zero for dormant customers.
        scales.append(100_000 + volume.to_numpy() / 3)
    for c in EXTRA_FLOWS:
        x['channel_' + c] = np.log1p(recent.groupby('user_id')[c].sum().reindex(x.index, fill_value=0))
    return x, np.stack(scales, axis=1)


def account_truth(tx, start, index):
    future = tx.loc[start : start + pd.Timedelta(days=27)]
    amounts = future.groupby('user_id')[CHANNELS].sum()
    known = amounts.reindex(index, fill_value=0)
    return known.to_numpy(), (amounts.sum() - known.sum()).to_numpy()


def forecast_shapes(daily, start, dates, cal):
    history = daily.loc[: start - pd.Timedelta(days=1)].tail(160)
    parts = []
    for c in CHANNELS:
        _, pred = periodic_median_base(history[c], cal.loc[history.index], cal.loc[dates])
        parts.append(pred.to_numpy() / pred.mean())
    return np.stack(parts, axis=1)


def run(direct=False):
    from catboost import CatBoostRegressor

    daily = pd.read_parquet(ROOT / 'data/processed/daily.parquet').set_index('report_date')
    tx = load_data()
    cal = build_calendar(daily.index[0], '2014-09-30').set_index('report_date')
    # Biweekly snapshots increase training coverage; labels are allowed to overlap only in training.
    bank = []
    for start in pd.date_range('2013-09-24', '2014-08-04', freq='14D'):
        x, scale = snapshot(tx, daily, start, direct)
        y, new = account_truth(tx, start, x.index)
        bank.append((start + pd.Timedelta(days=27), x, scale, y, new))
    outputs, logs = [], []
    for start in ORIGINS:
        dates = pd.date_range(start, start + pd.offsets.MonthEnd(0))
        past = [row for row in bank if row[0] < start]
        x, scale = snapshot(tx, daily, start, direct)
        train = pd.concat([row[1] for row in past]).fillna(0)
        target = np.concatenate([row[3] for row in past])
        exposure = np.concatenate([row[2] for row in past])
        weights = np.concatenate([np.full(len(row[1]), 2 ** (-(start - row[0]).days / 84)) for row in past])
        newcomers = np.median([row[4] for row in past[-4:]], axis=0)
        shape = forecast_shapes(daily, start, dates, cal)
        preds = {} if direct else {'recent': np.maximum(scale - 100_000, 0)}
        for variant in ['direct'] if direct else ['activity', 'enriched']:
            cols = (
                list(train.columns)
                if variant == 'enriched'
                else [c for c in train if c.startswith(('sum', 'count', 'recency'))]
            )
            predicted = []
            for j in range(3):
                model = CatBoostRegressor(
                    iterations=220,
                    depth=5,
                    learning_rate=0.045,
                    loss_function='Poisson',
                    task_type='GPU',
                    devices='0',
                    random_seed=42,
                    verbose=False,
                    allow_writing_files=False,
                    thread_count=5,
                )
                model.fit(
                    train[cols],
                    target[:, j] / exposure[:, j],
                    sample_weight=weights * exposure[:, j] / exposure[:, j].mean(),
                )
                multiplier = model.predict(x.reindex(columns=cols, fill_value=0), prediction_type='Exponent')
                predicted.append(multiplier * scale[:, j])
            preds[variant] = np.stack(predicted, axis=1)
        truth = None
        if start < SUBMISSION_DATES[0] and start + pd.Timedelta(days=27) <= daily.index.max():
            truth = account_truth(tx, start, x.index)
        for variant, accounts in preds.items():
            amounts = (accounts.sum(axis=0) + newcomers) / 28 * shape
            outputs.append(
                pd.DataFrame(
                    {
                        'date': dates,
                        'origin': start,
                        'model': variant,
                        'purchase': amounts[:, 0],
                        'redeem': amounts[:, 1] + amounts[:, 2],
                    }
                )
            )
            for j, c in enumerate(CHANNELS):
                rec = {
                    'origin': start,
                    'model': variant,
                    'channel': c,
                    'accounts': len(x),
                    'train_rows': len(train),
                    'last_train_label': past[-1][0],
                    'known_pred': accounts[:, j].sum(),
                    'new_pred': newcomers[j],
                }
                if truth is not None:
                    actual, new = truth
                    rec.update(
                        known_actual=actual[:, j].sum(),
                        new_actual=new[j],
                        account_mae=np.abs(accounts[:, j] - actual[:, j]).mean(),
                        predicted_top_decile_share=actual[
                            np.argsort(accounts[:, j])[-max(1, len(x) // 10) :], j
                        ].sum()
                        / actual[:, j].sum(),
                    )
                logs.append(rec)
        print(start.date(), len(train), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = 'direct' if direct else 'account'
    pd.concat(outputs).to_csv(OUT / f'{prefix}_daily.csv', index=False)
    pd.DataFrame(logs).to_csv(OUT / f'{prefix}_fits.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--direct', action='store_true', help='Count only voluntary purchase events')
    run(parser.parse_args().direct)
