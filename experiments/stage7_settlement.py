"""Walk forward over named holidays and test whether closed-day flows move to open days."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from experiments.stage4 import SAMPLE, summarize_fold
from experiments.stage7 import OUT as STAGE7
from experiments.stage7 import ROOT, TARGETS, WINDOWS, shifted_windows
from experiments.stage7_accounts import CHANNELS, OUT
from experiments.stage7_offsets import EXT, monday_windows, new_windows
from experiments.stage52 import member_matrix
from experiments.stage52_hybrid import replay
from experiments.stage52_members import collect
from src.features.calendar import CONFIG, build_calendar
from src.submission import write_submission


def holiday_design(calendar):
    # For each closed day, debit one unit and credit the nearest open day on each side
    # in separate columns. Subtract the ordinary weekend schedule already in the baseline.
    def allocation(open_days):
        result = np.zeros((len(open_days), 2))
        opens = np.flatnonzero(open_days)
        for day in np.flatnonzero(~open_days):
            pivot = opens.searchsorted(day)
            if pivot:
                result[day, 0] -= 1
                result[opens[pivot - 1], 0] += 1
            if pivot < len(opens):
                result[day, 1] -= 1
                result[opens[pivot], 1] += 1
        return result

    # Extend the calculation past the last closure so that missing a right endpoint
    # does not erase the debit inside a fully scheduled holiday.
    def padded(mask):
        return allocation(np.r_[True, mask, True])[1:-1]

    physical = padded(calendar.is_workday) - padded(calendar.weekday < 5)
    return {
        'calendar_flags': calendar[['is_holiday', 'is_makeup_workday']].to_numpy(dtype=float),
        'settlement': physical,
    }


def fit_coefficients(x, relative, positive):
    # Four unit pseudo-observations per coefficient. Only strictly earlier labels enter.
    design = np.vstack([x, np.eye(x.shape[1]) * 2])
    targets = np.vstack([relative, np.zeros((x.shape[1], relative.shape[1]))])
    return np.column_stack(
        [lsq_linear(design, col, bounds=(0 if positive else -np.inf, np.inf)).x for col in targets.T]
    )


def long_weekend_dates(calendar):
    """Friday, closed Monday, and reopening Tuesday around an isolated three-day weekend."""
    work = calendar.is_workday
    monday = (
        (calendar.weekday == 0)
        & calendar.is_holiday
        & ~work
        & ~work.shift(1, fill_value=True)
        & ~work.shift(2, fill_value=True)
        & work.shift(3, fill_value=False)
        & work.shift(-1, fill_value=False)
    )
    return monday | monday.shift(-3, fill_value=False) | monday.shift(1, fill_value=False)


def run(members_path=None):
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    calendar = build_calendar(config['coverage_start'], config['coverage_end']).set_index('report_date')
    designs = holiday_design(calendar)
    long_weekend = long_weekend_dates(calendar)
    frame = pd.read_parquet(ROOT / 'data/processed/daily.parquet').set_index('report_date')
    flows = frame[CHANNELS]
    ordinary = ~(calendar.is_holiday | calendar.is_makeup_workday)
    # Compute training residuals from a one-sided same-weekday median. No future interpolation.
    reference = flows.where(ordinary, axis=0)
    for weekday in range(7):
        mask = flows.index.weekday == weekday
        reference.loc[mask] = reference.loc[mask].shift().rolling(6, min_periods=3).median()
    residual = (flows / reference - 1).clip(-0.85, 1.5).dropna()
    windows = {}
    for holiday in config['holidays']:
        begin, end = map(pd.Timestamp, [holiday['start'], holiday['end']])
        if end <= flows.index.max():
            dates = pd.date_range(begin - pd.Timedelta(days=6), end + pd.Timedelta(days=3))
            windows[f'{begin.year}_{holiday["name"]}'] = ('event', dates)
    logs, preds, fits = [], [], []
    parent = pd.concat(
        [
            pd.read_csv(path, parse_dates=['date'])
            for path in (
                STAGE7 / 'baseline.csv',
                STAGE7 / 'shifted_baseline.csv',
                EXT / 'offset_baseline.csv',
                EXT / 'monday_baseline.csv',
            )
        ]
    )
    members = pd.read_csv(members_path, parse_dates=['date']) if members_path else collect()
    replay(members)
    april = members[members.fold == 'april'].set_index('date', verify_integrity=True).sort_index()
    # The first warm origin has no matured purchase calibration residuals (unit multiplier).
    warm = pd.DataFrame(
        {
            'purchase': member_matrix(april, 'soft_masked')[:, 0].mean(axis=-1),
            'redeem': member_matrix(april, 'minisofts')[:, 1].mean(axis=-1),
        },
        index=april.index,
    )
    dates_april = pd.date_range('2014-04-01', '2014-04-30')
    if not warm.index.equals(dates_april):
        raise ValueError('Incomplete warm member predictions')
    parent = pd.concat([parent, warm.reset_index().assign(fold='april_warm')])
    windows['april_warm'] = ('warm', dates_april)
    for fold, (family, dates) in (
        windows | WINDOWS | shifted_windows() | new_windows() | monday_windows()
    ).items():
        start = dates[0]
        past = flows.loc[flows.index < start].where(ordinary, axis=0)
        baseline = past.tail(42).groupby(past.tail(42).index.weekday).median().loc[dates.weekday].to_numpy()
        hist = residual.loc[residual.index < start]
        forecasts = {'weekday': baseline}
        for name, design in designs.items():
            x = design[calendar.index.get_indexer(hist.index)]
            coefficients = fit_coefficients(x, hist.to_numpy(), name == 'settlement')
            future = design[calendar.index.get_indexer(dates)] @ coefficients
            forecasts[name] = baseline * np.maximum(0.15, 1 + future)
            for j, channel in enumerate(CHANNELS):
                fits.append(
                    {
                        'fold': fold,
                        'model': name,
                        'channel': channel,
                        'origin': start,
                        'last_label': hist.index.max(),
                        'active_train_days': (x != 0).any(axis=1).sum(),
                        'first_coef': coefficients[0, j],
                        'second_coef': coefficients[1, j],
                    }
                )
        gross = {
            name: np.column_stack([channels[:, 0], channels[:, 1:].sum(axis=1)])
            for name, channels in forecasts.items()
        }
        if family != 'event':
            hybrid = parent[parent.fold == fold].set_index('date', verify_integrity=True).loc[dates, TARGETS]
            # Estimate ordinary-day levels from the parent's own future forecasts, never realized flows.
            special = (
                (designs['settlement'] != 0).any(axis=1)
                | calendar.is_holiday.to_numpy()
                | calendar.is_makeup_workday.to_numpy()
            )[calendar.index.get_indexer(dates)]
            normal = hybrid[~special].groupby(hybrid.index[~special].weekday).median()
            neutral = hybrid.to_numpy().copy()
            for day in np.flatnonzero(special):
                if dates[day].weekday() in normal.index:
                    neutral[day] = normal.loc[dates[day].weekday()]
            gross['hybrid'] = hybrid.to_numpy()
            gross['hybrid_neutral'] = neutral
            for method in designs:
                gross['hybrid_' + method] = neutral * (gross[method] / gross['weekday'])
            # Isolate the transfer mechanism from replacing ordinary weekend forecasts
            # that happen to be labeled as part of a public holiday.
            active = (designs['settlement'][calendar.index.get_indexer(dates)] != 0).any(axis=1)
            gross['pressure_only'] = np.where(active[:, None], gross['hybrid_settlement'], hybrid.to_numpy())
            gross['long_weekend_settlement'] = np.where(
                long_weekend.loc[dates].to_numpy()[:, None], gross['pressure_only'], hybrid.to_numpy()
            )
        for model, forecast in gross.items():
            preds.append(pd.DataFrame(forecast, columns=TARGETS, index=dates).assign(fold=fold, model=model))
            if family != 'deploy':
                logs.append(
                    dict(
                        fold=fold,
                        family=family,
                        model=model,
                        **summarize_fold(frame.loc[dates, TARGETS].to_numpy(), forecast),
                    )
                )
    output = pd.concat(preds).rename_axis('date')
    output.to_csv(OUT / 'settlement_daily.csv')
    candidate = output[(output.model == 'long_weekend_settlement') & (output.fold == 'september')]
    replayed = write_submission(
        candidate.rename_axis('report_date').reset_index(),
        ROOT / 'data/cache/stage7_settlement/long_weekend_settlement.csv',
        SAMPLE,
    )
    released = ROOT / 'results/submissions/stage7/long_weekend_settlement.csv'
    if replayed.read_bytes() != released.read_bytes():
        raise ValueError('Settlement replay differs from the scored submission')
    pd.DataFrame(fits).to_csv(OUT / 'settlement_fits.csv', index=False)
    pd.DataFrame(logs).to_csv(OUT / 'settlement_folds.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--members', type=Path, help='Existing Stage 5.2 member cache, checked against frozen metrics'
    )
    run(parser.parse_args().members)
