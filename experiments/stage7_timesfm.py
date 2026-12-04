"""Evaluate independent TimesFM point forecasts, with and without a calendar residual."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage7 import ROOT, WINDOWS, shifted_windows
from experiments.stage7_offsets import EXT, monday_windows, new_windows
from src.features.calendar import build_calendar
from src.models.chronos2 import periodic_median_base


def run(weights, mondays=False):
    import timesfm

    with (weights / 'model.safetensors').open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != '2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8':
        raise ValueError('Unexpected TimesFM 2.5 checkpoint')
    model = timesfm.TimesFM_2p5_200M_torch(torch_compile=False)
    model.load_checkpoint(str(weights))
    model.compile(
        timesfm.ForecastConfig(
            max_context=256,
            max_horizon=128,
            normalize_inputs=True,
            per_core_batch_size=8,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            fix_quantile_crossing=True,
        )
    )
    print(model.model.device, flush=True)
    daily = pd.read_parquet(ROOT / 'data/processed/daily.parquet').set_index('report_date')
    calendar = build_calendar(daily.index[0], WINDOWS['september'][1][-1]).set_index('report_date')
    outputs, weekly = [], []
    windows = monday_windows() if mondays else WINDOWS | shifted_windows() | new_windows()
    for fold, (_, dates) in windows.items():
        hist = daily.loc[daily.index < dates[0]].tail(256)
        inputs, bases = [], []
        for col in ['purchase', 'redeem', 'consume_amt', 'transfer_amt']:
            s = hist[col]
            past, future = periodic_median_base(s, calendar.loc[hist.index], calendar.loc[dates])
            inputs.extend([s.to_numpy() / 1e8, np.log(s.clip(lower=1) / past).to_numpy()])
            bases.append(future.to_numpy())
        point, _ = model.forecast(horizon=len(dates), inputs=inputs)
        for name, channels in [
            ('timesfm_direct', np.maximum(point[::2] * 1e8, 0)),
            ('timesfm_residual', np.exp(np.clip(point[1::2], -1.0, 1.0)) * np.stack(bases)),
            ('periodic', np.stack(bases)),
        ]:
            for suffix, redeem in [('total', channels[1]), ('split', channels[2] + channels[3])]:
                outputs.append(
                    pd.DataFrame(
                        {
                            'date': dates,
                            'fold': fold,
                            'model': name + '_' + suffix,
                            'purchase': channels[0],
                            'redeem': redeem,
                        }
                    )
                )
        # Non-overlapping weeks are aligned backwards from each cutoff. Weekly averages use every observed day once.
        for block in (7, 14):
            past = daily.loc[daily.index < dates[0], ['purchase', 'consume_amt', 'transfer_amt']].to_numpy()
            aligned = past[-(len(past) // block) * block :].reshape(-1, block, 3).mean(axis=1) / 1e8
            coarse, _ = model.forecast(horizon=int(np.ceil(len(dates) / block)), inputs=list(aligned.T))
            coarse = np.maximum(coarse, 0) * 1e8
            block_index = np.arange(len(dates)) // block
            weekly.append(
                pd.DataFrame(
                    {
                        'date': dates,
                        'fold': fold,
                        'model': f'block{block}',
                        'purchase': coarse[0, block_index],
                        'redeem': (coarse[1] + coarse[2])[block_index],
                    }
                )
            )
        print(fold, flush=True)
    EXT.mkdir(parents=True, exist_ok=True)
    pd.concat(weekly, ignore_index=True).to_csv(
        EXT / ('timesfm_blocks_monday.csv' if mondays else 'timesfm_blocks.csv'), index=False
    )
    pd.concat(outputs, ignore_index=True).to_csv(
        EXT / ('timesfm_daily_monday.csv' if mondays else 'timesfm_daily.csv'), index=False
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--mondays', action='store_true')
    args = parser.parse_args()
    run(args.weights, args.mondays)
