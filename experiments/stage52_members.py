"""Generate real cutoff-scoped ensemble member forecasts for Stage 5.2."""
from functools import partial

import numpy as np
import pandas as pd

from experiments.stage3 import DEFAULT_DAILY, read_daily
from experiments.stage35_ensemble import DEFAULT_ARCHIVE, archive_inputs, load_pipeline
from experiments.stage4 import END, fold_windows
from experiments.stage4_models import AMOUNTS, archive_run, calibrate
from src.features.calendar import build_calendar
from src.models.baselines import DATE_COLUMN, TARGET_COLUMNS
from src.submission import SUBMISSION_DATES

MEMBERS = ('catboost', 'lgbm_amount', 'nlinear', 'minisofts')


def calendar_features(dates):
    cal = build_calendar(dates[0], dates[-1])
    features = {}
    for name, values, period in [('weekday', cal.weekday, 7), ('day', dates.day, 31)]:
        phase = 2 * np.pi * values / period
        features[name + '_sin'] = np.sin(phase)
        features[name + '_cos'] = np.cos(phase)
    for name in ('is_workday', 'is_holiday', 'is_makeup_workday'):
        features[name] = cal[name]
    for name in ('days_to_holiday', 'days_since_holiday'):
        features[name] = 1 - cal[name].fillna(7).clip(upper=7) / 7
    return pd.DataFrame(features).to_numpy(dtype=float)


def periodic_windows(module, source, store):
    """Fit V1-style seasonal bases at each training origin, before seeing its labels."""
    neural = source.loc[source.dt.ge('2014-01-01')].reset_index(drop=True)
    windows = {}
    for i in range(28, len(neural) + 1):
        last = neural.dt.iat[i - 1]
        if last not in store:
            observed = neural.iloc[:i].copy()
            if last >= pd.Timestamp('2014-03-28'):
                observed = observed.loc[observed.dt.ge('2014-03-01')].copy()
            observed[list(AMOUNTS)] = observed[list(AMOUNTS)].astype(float)
            past = neural.iloc[i-28:i]
            dates = pd.date_range(last + pd.Timedelta(days=1), periods=31)
            desired = module.add_calendar_features(pd.DataFrame({'dt': past.dt.tolist() + dates.tolist()}))
            base = np.column_stack([module.fit_predict_periodic_base(observed, desired, c)[1] for c in AMOUNTS])
            store[last] = np.log(past[list(AMOUNTS)].to_numpy() / base[:28]), base[28:]
        windows[i] = store[last]
    return windows


def collect(windows=None):
    import torch
    from experiments.stage52_calendar import forecast

    torch.set_num_threads(2)
    module = load_pipeline(DEFAULT_ARCHIVE, 'v1')
    module.CatBoostRegressor = partial(module.CatBoostRegressor, allow_writing_files=False, thread_count=2)
    daily = read_daily(DEFAULT_DAILY, END)
    actual = daily.set_index(DATE_COLUMN)[list(TARGET_COLUMNS)]
    if windows is None:
        windows = {'april': ('warm', pd.date_range('2014-04-01', '2014-04-30')), **fold_windows(),
                   'september': ('deploy', SUBMISSION_DATES)}
    rows = []
    bases = {}
    for fold, (family, dates) in windows.items():
        print(fold, flush=True)
        history = daily.loc[daily[DATE_COLUMN] < dates[0]]
        source, future = archive_inputs(module, 'v1', history, dates)
        v1, _, raw, state = archive_run(module, source, future)
        neural = history.loc[history[DATE_COLUMN] >= '2014-01-01']
        cal = calendar_features(pd.DatetimeIndex(neural[DATE_COLUMN]).append(dates))
        for name, inject in [('soft_calendar', True), ('soft_masked', False)]:
            raw[name] = forecast(neural[list(TARGET_COLUMNS)].to_numpy(), cal, len(dates), inject=inject)
        periodic = periodic_windows(module, source, bases)
        for name, inject in [('periodic_calendar', True), ('periodic_masked', False)]:
            raw[name] = forecast(neural[list(TARGET_COLUMNS)].to_numpy(), cal, len(dates),
                                 inject=inject, periodic=periodic)
        # The V1 holiday adjustment is affine per target/date; any convex blend commutes.
        preds = {name: calibrate(module, future, values.astype(float), state) for name, values in raw.items()}
        np.testing.assert_allclose(np.mean([preds[k] for k in MEMBERS], axis=0), v1, rtol=1e-12)
        frame = pd.DataFrame({'date': dates, 'fold': fold, 'family': family})
        for t, target in enumerate(TARGET_COLUMNS):
            frame['actual_' + target] = actual.reindex(dates)[target].to_numpy()
            for name, values in preds.items():
                frame[name + '_' + target] = values[:, t]
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)
