"""Direct multi-horizon regression on cutoff-frozen account activity cohorts."""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from experiments.stage7 import ROOT, WINDOWS, shifted_windows
from experiments.stage7_offsets import EXT, new_windows
from src.features.calendar import build_calendar

FLOWS = ['total_purchase_amt', 'consume_amt', 'transfer_amt']


class CohortHistory:
    def __init__(self):
        tx = pd.read_parquet(
            ROOT / 'data/processed/transactions.parquet', columns=['user_id', 'report_date', *FLOWS]
        ).sort_values('report_date')
        self.calendar = build_calendar(tx.report_date.min(), '2014-09-30').set_index('report_date')
        self.day = self.calendar.index.get_indexer(tx.report_date)
        self.user, users = pd.factorize(tx.user_id)
        self.users = len(users)
        self.flows = tx[FLOWS].to_numpy(dtype=float)

    def origin(self, start, horizon, grouped, labels):
        s = self.calendar.index.get_loc(start)
        # Only the past determines membership. Previously unseen users enter the inactive stratum.
        left, cut, right = self.day.searchsorted([s - 56, s, s + horizon if labels else s])
        recent = self.day.searchsorted(s - 28)
        keys = self.user[recent:cut]
        activity = self.flows[recent:cut].sum(axis=1)
        volume = np.bincount(keys, weights=activity, minlength=self.users)
        frequency = np.bincount(keys, weights=activity > 0, minlength=self.users)
        segment = np.select([volume == 0, volume >= 5e6, frequency >= 8], [0, 3, 2], default=1)
        if not grouped:
            segment[:] = 0
        n = 4 if grouped else 1
        days = 56 + (horizon if labels else 0)
        flat = (self.day[left:right] - s + 56) * n + segment[self.user[left:right]]
        cube = np.stack(
            [
                np.bincount(flat, weights=flow, minlength=days * n).reshape(days, n)
                for flow in self.flows[left:right].T
            ],
            axis=-1,
        )
        past = cube[:56]
        scale = past[-28:].sum(axis=1).mean(axis=0)
        future = self.calendar.iloc[s : s + horizon]
        dow = self.calendar.index[s - 56 : s].weekday
        rows = []
        for k, (date, cal) in enumerate(future.iterrows()):
            same = past[dow == date.weekday()]
            for group in range(n):
                for j in range(3):
                    row = {
                        'channel': j,
                        'group': group,
                        'lead': k + 1,
                        'dow': date.weekday(),
                        'dom': date.day,
                        'remaining': date.days_in_month - date.day,
                        'work': int(cal.is_workday),
                        'holiday': int(cal.is_holiday),
                        'makeup': int(cal.is_makeup_workday),
                        'pre': int(cal.is_pre_holiday),
                        'post': int(cal.is_post_holiday),
                        'level': np.log1p(scale[j]),
                        'share7': past[-7:, group, j].mean() / scale[j],
                        'share28': past[-28:, group, j].mean() / scale[j],
                        'prior28': past[:28, group, j].mean() / scale[j],
                        'weekday4': same[-4:, group, j].mean() / scale[j],
                        'weekday8': same[:, group, j].mean() / scale[j],
                        'trend': past[-7:, :, j].sum(axis=1).mean() / scale[j],
                        'scale': scale[j],
                        'origin': start,
                        'date': date,
                    }
                    if labels:
                        row['label'] = np.log(0.01 + cube[56 + k, group, j] / scale[j])
                    rows.append(row)
        return pd.DataFrame(rows)


def run():
    panel = CohortHistory()
    outputs, logs = [], []
    windows = WINDOWS | shifted_windows() | new_windows()
    for grouped in (False, True):
        # Advance by four days so historical training origins cover all weekdays.
        starts = pd.date_range('2013-10-01', '2014-08-01', freq='4D')
        bank = pd.concat([panel.origin(s, 31, grouped, True) for s in starts], ignore_index=True)
        features = bank.columns.difference(['origin', 'date', 'label', 'scale']).tolist()
        for fold, (_, dates) in windows.items():
            start = dates[0]
            train = bank[bank.date.lt(start)]
            assert train.date.max() < start
            test = panel.origin(start, len(dates), grouped, False)
            model = CatBoostRegressor(
                iterations=260,
                depth=5,
                learning_rate=0.06,
                loss_function='MAE',
                random_seed=42,
                thread_count=6,
                allow_writing_files=False,
                verbose=False,
            )
            weights = 2 ** (-(start - train.date).dt.days.to_numpy() / 84)
            model.fit(train[features], train.label, sample_weight=weights)
            test['amount'] = (np.exp(model.predict(test[features])) - 0.01).clip(min=0) * test.scale
            sums = test.groupby(['date', 'channel']).amount.sum().unstack()
            name = 'cohort' if grouped else 'aggregate'
            outputs.append(
                pd.DataFrame({'purchase': sums[0], 'redeem': sums[1] + sums[2]}).assign(model=name, fold=fold)
            )
            logs.append(
                {
                    'fold': fold,
                    'model': name,
                    'rows': len(train),
                    'origins': train.origin.nunique(),
                    'last_label': train.date.max(),
                    'trees': model.tree_count_,
                }
            )
            print(name, fold, flush=True)
    pd.concat(outputs).to_csv(EXT / 'cohort_daily.csv')
    pd.DataFrame(logs).to_csv(EXT / 'cohort_training.csv', index=False)


if __name__ == '__main__':
    EXT.mkdir(parents=True, exist_ok=True)
    run()
