"""Estimate prospective changes in account balances and reconcile gross flows to predicted net."""

import numpy as np
import pandas as pd

from experiments.stage4 import summarize_fold
from experiments.stage7 import OUT as STAGE7
from experiments.stage7 import ROOT, TARGETS, WINDOWS, shifted_windows
from experiments.stage7_accounts import OUT
from experiments.stage7_offsets import EXT, monday_windows, new_windows


class StockPanel:
    def __init__(self, tx):
        tx = tx.sort_values(['user_id', 'report_date'])
        self.dates = pd.date_range(tx.report_date.min(), tx.report_date.max())
        user, ids = pd.factorize(tx.user_id)
        self.first = np.full(len(ids), len(self.dates))
        day = self.dates.get_indexer(tx.report_date)
        np.minimum.at(self.first, user, day)
        # Carry the latest observed closing stock while an account has no new record.
        matrix = np.full((len(self.dates), len(ids)), np.nan)
        matrix[day, user] = tx.tBalance
        self.stock = pd.DataFrame(matrix).ffill().fillna(0).to_numpy()
        flows = tx.total_purchase_amt - tx.total_redeem_amt
        self.identity = {
            'rows': len(tx),
            'inconsistent_rows': int((tx.tBalance - tx.yBalance != flows).sum()),
            'row_abs_residual': int((tx.tBalance - tx.yBalance - flows).abs().sum()),
        }
        total = flows.groupby(tx.report_date).sum().reindex(self.dates, fill_value=0)
        diff = self.stock.sum(axis=1)[1:] - self.stock.sum(axis=1)[:-1] - total.to_numpy()[1:]
        self.identity.update(
            stock_net_daily_mae=float(np.abs(diff).mean()) if len(diff) else 0.0,
            stock_net_max_abs=float(np.abs(diff).max(initial=0)),
        )

    def state(self, k, grouped):
        if not 29 <= k <= len(self.dates):
            raise ValueError('State requires 29 prior observations and a cutoff within the panel')
        known = self.first < k
        initial = self.stock[k - 1]
        lag = self.stock[k - 29]
        tier = np.digitize(initial, [1, 10_000, 100_000, 1_000_000, 5_000_000])
        direction = np.where(
            initial - lag > 0.25 * (lag + 10_000), 2, np.where(lag - initial > 0.25 * (lag + 10_000), 0, 1)
        )
        groups = (tier * 3 + direction) if grouped else np.zeros_like(tier)
        exposure = initial + 50_000
        return groups[known], exposure[known], known

    def transition(self, k, grouped):
        groups, exp, known = self.state(k, grouped)
        delta = self.stock[k + 27] - self.stock[k - 1]
        denominator = np.bincount(groups, weights=exp, minlength=18)
        change = np.bincount(groups, weights=delta[known], minlength=18)
        return denominator, change, delta[~known].sum()

    def predict(self, k, grouped):
        groups, exp, _ = self.state(k, grouped)
        current = np.bincount(groups, weights=exp, minlength=18)
        # Nonoverlapping, fully matured past 28-day transitions, anchored to this cutoff.
        starts = np.arange(k - 28, max(k - 28 * 6, 29) - 1, -28)
        records = [self.transition(i, grouped) for i in starts]
        if not records:
            return 0.0
        capital, changes, new = map(np.stack, zip(*records))
        weights = np.exp2(-np.arange(len(starts)) / 2)
        total = (capital * weights[:, None]).sum(axis=0)
        rate = (changes * weights[:, None]).sum(axis=0) / (total + 1_000_000)
        return float(rate @ current + np.average(new, weights=weights))


def reconcile(values, net):
    sums = values.sum(axis=0)
    turnover = sums.sum()
    net = np.clip(net, -0.95 * turnover, 0.95 * turnover)
    desired = np.array([(turnover + net) / 2, (turnover - net) / 2])
    result = np.empty_like(values, dtype=float)
    positive = sums > 0
    result[:, positive] = values[:, positive] * desired[positive] / sums[positive]
    result[:, ~positive] = desired[~positive] / len(values)
    return result


def previous_flows(daily, start):
    dates = pd.date_range(end=start - pd.Timedelta(days=1), periods=28)
    return daily[TARGETS].reindex(dates, fill_value=0)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    tx = pd.read_parquet(
        ROOT / 'data/processed/transactions.parquet',
        columns=['report_date', 'user_id', 'total_purchase_amt', 'total_redeem_amt', 'tBalance', 'yBalance'],
    )
    panel = StockPanel(tx)
    pd.DataFrame([panel.identity]).to_csv(OUT / 'stock_identity.csv', index=False)
    daily = pd.read_parquet(ROOT / 'data/processed/daily.parquet').set_index('report_date')
    base = pd.concat(
        [
            pd.read_csv(p, parse_dates=['date'])
            for p in [
                STAGE7 / 'baseline.csv',
                STAGE7 / 'shifted_baseline.csv',
                EXT / 'offset_baseline.csv',
                EXT / 'monday_baseline.csv',
            ]
        ]
    )
    early = {
        f'earlier_{s:%Y-%m}': ('earlier', pd.date_range(s, s + pd.offsets.MonthEnd(0)))
        for s in pd.date_range('2013-10-01', '2014-04-01', freq='MS')
    }
    metrics, preds, logs = [], [], []
    for fold, (family, dates) in (
        early | WINDOWS | shifted_windows() | new_windows() | monday_windows()
    ).items():
        k = (dates[0] - panel.dates[0]).days
        past = previous_flows(daily, dates[0])
        weekday = past.groupby(past.index.weekday)[TARGETS].mean().loc[dates.weekday].to_numpy()
        parents = {'weekday': weekday}
        if family != 'earlier':
            parents['hybrid'] = (
                base[base.fold == fold]
                .set_index('date', verify_integrity=True)
                .loc[dates, TARGETS]
                .to_numpy()
            )
        nets = {
            'flat': 0.0,
            'momentum': (past.purchase - past.redeem).sum() / 28,
            'pooled': panel.predict(k, False) / 28,
            'stock_groups': panel.predict(k, True) / 28,
        }
        logs.append(
            dict(
                fold=fold,
                family=family,
                **nets,
                actual=(daily.loc[dates, 'purchase'] - daily.loc[dates, 'redeem']).mean()
                if family != 'deploy'
                else np.nan,
            )
        )
        for parent, values in parents.items():
            forecasts = {parent: values}
            for model, n in nets.items():
                forecasts[parent + '_' + model] = reconcile(values, n * len(dates))
            for name, forecast in forecasts.items():
                preds.append(
                    pd.DataFrame(forecast, index=dates, columns=TARGETS).assign(model=name, fold=fold)
                )
                if family != 'deploy':
                    metrics.append(
                        dict(
                            fold=fold,
                            family=family,
                            model=name,
                            **summarize_fold(daily.loc[dates, TARGETS].to_numpy(), forecast),
                        )
                    )
    pd.DataFrame(metrics).to_csv(OUT / 'stock_folds.csv', index=False)
    pd.concat(preds).rename_axis('date').to_csv(OUT / 'stock_daily.csv')
    pd.DataFrame(logs).to_csv(OUT / 'net_volume.csv', index=False)


if __name__ == '__main__':
    run()
