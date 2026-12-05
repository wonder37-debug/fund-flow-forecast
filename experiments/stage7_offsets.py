"""Fresh Stage 5.2 control origins for the Stage 7 extension."""

import argparse
from pathlib import Path

import pandas as pd

from experiments.stage7 import OUT, TARGETS, freeze, hybrid_values, purchase_ratios
from experiments.stage52_members import collect

EXT = OUT / 'extension'


def new_windows():
    starts = pd.date_range('2014-04-01', '2014-07-01', freq='MS')
    return {
        f'offset_{d:%Y-%m-%d}': ('offset', pd.date_range(d, periods=30))
        for offset in (7, 22)
        for d in starts + pd.Timedelta(days=offset)
    }


def monday_windows():
    # Last Monday of each complete development month, matching September 1's weekday.
    starts = pd.date_range('2014-04-01', '2014-07-31', freq='W-MON')
    return {
        f'monday_{d:%Y-%m-%d}': ('monday', pd.date_range(d, periods=30))
        for d in starts
        if (d + pd.Timedelta(days=7)).month != d.month
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--members', type=Path)
    parser.add_argument('--mondays', action='store_true')
    args = parser.parse_args()
    bank = pd.read_csv(args.members, parse_dates=['date']) if args.members else collect()
    freeze(bank)
    ratios = purchase_ratios(bank)
    windows = monday_windows() if args.mondays else new_windows()
    rows = []
    members = collect(windows)
    for fold, (_, dates) in windows.items():
        frame = members[members.fold.eq(fold)].set_index('date', verify_integrity=True).loc[dates]
        values = hybrid_values(frame, ratios, dates[0])
        rows.append(pd.DataFrame(values, columns=TARGETS).assign(date=dates, fold=fold))
    EXT.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(
        EXT / ('monday_baseline.csv' if args.mondays else 'offset_baseline.csv'), index=False
    )
