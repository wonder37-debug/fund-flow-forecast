"""Chronos-2 inference with as-of transaction cohorts and lagged forecast origins."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage7 import ROOT, WINDOWS, shifted_windows
from experiments.stage7_offsets import EXT, monday_windows, new_windows
from src.data.reference import daily_panel, load_ledger
from src.models.chronos2 import Chronos2Config, Chronos2Forecaster


def dynamic_panels(ledger):
    rows = ledger.loc[ledger.nonzero].sort_values(['user_id', 'report_date']).copy()
    day = (rows.report_date - rows.report_date.min()).dt.days.to_numpy()
    user = pd.factorize(rows.user_id)[0]
    # Gaps between users exceed the lookback, so search never spills into another account.
    key = user * (day.max() + 32) + day
    events = key[rows.redeem.gt(0)]
    prior = np.searchsorted(events, key) - np.searchsorted(events, key - 28)
    age = (rows.report_date - rows.groupby('user_id').report_date.transform('min')).dt.days
    dates = pd.date_range(rows.report_date.min(), rows.report_date.max(), name='report_date')
    panels = {}
    for name, group in [
        ('tenure', np.where(age < 30, 'new', 'seasoned')),
        ('frequency', np.select([prior == 0, prior < 4], ['inactive', 'occasional'], default='repeat')),
    ]:
        groups = rows.assign(segment=group).groupby(['segment', 'report_date'])
        panel = (
            groups[['purchase', 'consume', 'transfer', 'redeem', 'balance']]
            .sum()
            .join(groups.size().rename('users'))
        )
        levels = ['new', 'seasoned'] if name == 'tenure' else ['inactive', 'occasional', 'repeat']
        index = pd.MultiIndex.from_product([levels, dates], names=panel.index.names)
        panels[name] = panel.reindex(index, fill_value=0)
    return panels


def run(weights, mondays=False):
    import torch
    from chronos import Chronos2Pipeline

    with (weights / 'model.safetensors').open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != 'ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42':
        raise ValueError('Unexpected Chronos-2 checkpoint')
    pipeline = Chronos2Pipeline.from_pretrained(str(weights), device_map='cuda')
    print(torch.cuda.get_device_name(), pipeline.model.device, flush=True)
    model = Chronos2Forecaster(pipeline, Chronos2Config(mode='split_redeem', grouped=True, use_calendar=True))
    ledger, actual = load_ledger(ROOT / 'Purchase Redemption Data')
    panels = dynamic_panels(ledger)
    rows = []
    windows = monday_windows() if mondays else WINDOWS | shifted_windows() | new_windows()
    for fold, (_, dates) in windows.items():
        for name in ['standard', 'lag7', 'tenure', 'frequency']:
            lag = 7 if name == 'lag7' else 0
            start = dates[0] - pd.Timedelta(days=lag)
            cutoff = start - pd.Timedelta(days=1)
            if name in panels:
                panel = panels[name]
                panel = panel.loc[panel.index.get_level_values('report_date') <= cutoff]
            else:
                panel = daily_panel(ledger, cutoff)
            np.testing.assert_array_equal(
                panel.groupby(level='report_date').redeem.sum(), actual.loc[:cutoff, 'redeem']
            )
            pred, _ = model.predict(panel, pd.date_range(start, dates[-1]))
            rows.append(pred.loc[dates].assign(fold=fold, model=name))
        print(fold, flush=True)
    EXT.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).rename_axis('date').to_csv(
        EXT / ('chronos_gpu_monday.csv' if mondays else 'chronos_gpu.csv')
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--mondays', action='store_true')
    args = parser.parse_args()
    run(args.weights, args.mondays)
