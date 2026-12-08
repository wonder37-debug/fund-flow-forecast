"""Cutoff-scoped interventions around the local Gemini V1 pipeline."""

from functools import partial
import warnings

import numpy as np
import pandas as pd

from experiments.stage35_components import _trace_archived_call
from experiments.stage35_ensemble import ARCHIVE_COLUMNS, archive_inputs
from src.features.calendar import build_calendar
from src.models.baselines import DATE_COLUMN


SEEDS = (42, 1024, 2024, 7, 99)
CHANNELS = ('consume_amt', 'transfer_amt')
AMOUNTS = tuple(ARCHIVE_COLUMNS.values())
START = pd.Timestamp('2014-03-01')


def tree_parameters(training_rows):
    if training_rows < 24:
        raise ValueError('Stage 4 LightGBM requires at least 24 training rows')
    return dict(min_child_samples=12, max_depth=3, num_leaves=7, colsample_bytree=.8)


def calendar_features(dates):
    cal = build_calendar(dates.min(), dates.max()).set_index(DATE_COLUMN).loc[dates]
    return pd.DataFrame({
        'dis_to_holiday': cal['days_to_holiday'].clip(upper=14).fillna(14).astype(float),
        'dis_from_holiendday': cal['days_since_holiday'].clip(upper=14).fillna(14).astype(float),
        'is_work_on_sunday': (cal['is_makeup_workday'] & cal['weekday'].eq(6)).astype(float),
    }, index=dates)


def asof_week_features(amounts, origins, target_dates):
    """Use expanding and recent weekday summaries of transactions known at each origin."""
    if not amounts.index.is_monotonic_increasing or not amounts.index.is_unique:
        raise ValueError('Amounts must have ordered unique dates')
    if len(origins) != len(target_dates) or (origins >= target_dates).any():
        raise ValueError('Each target date must follow its observation origin')
    # A minimum warm-up is required. Missing early rows stay missing for tree learners.
    values = []
    for origin, weekday in zip(origins, target_dates.dayofweek, strict=True):
        past = amounts.loc[:origin]
        recent = past.tail(28)
        weekday_past = past.loc[past.index.dayofweek == weekday]
        weekday_recent = recent.loc[recent.index.dayofweek == weekday]
        values.append((weekday_past.median() / past.median(),
                       weekday_recent.mean() / weekday_past.mean(), recent.mean() / past.mean())
                      if len(past) >= 14 and past.median() > 0 and weekday_past.mean() > 0
                      else (np.nan, np.nan, np.nan))
    return pd.DataFrame(values, index=target_dates, columns=['expanding_weekday', 'recent_weekday', 'recent_level'])


def mixed_periodic_base(original, train, future, column):
    """Average two fully debiased weekday × month-day bases after the same weekday winsorization."""
    median_train, median_future, median_weekday = original(train, future, column)
    tr = train.copy()
    tr[column] = tr[column].astype(float)
    for _, group in tr.groupby('weekday'):
        if len(group) >= 5:
            lo, hi = group[column].quantile([.05, .95])
            tr.loc[group.index, column] = group[column].clip(lo, hi)
    week = tr['dt'].dt.isocalendar().week.astype(int) + tr['dt'].dt.year * 100
    relative = tr[column] / tr.groupby(week)[column].transform('mean').clip(lower=1)
    weekday = relative.groupby(tr['weekday']).mean()
    weekday /= weekday.mean()
    day_amount = tr.groupby('day')[column].mean()
    day_weekday = tr['weekday'].map(weekday).groupby(tr['day']).mean()
    day_base = day_amount / day_weekday

    def mean_prediction(frame):
        return (frame['day'].map(day_base).fillna(day_base.median()) * frame['weekday'].map(weekday)).to_numpy()

    return ((median_train + mean_prediction(train)) / 2,
            (median_future + mean_prediction(future)) / 2,
            {day: (value + weekday[day]) / 2 for day, value in median_weekday.items()})


def calibrate(module, future, raw, state):
    return np.column_stack([
        np.maximum(module.apply_isomorphic_holiday_calibration(
            state['tr_trunc'], future, state[f'b{short}_tr'], state[f'b{short}_tg'], raw[:, index], column
        )[0], 0)
        for index, (short, column) in enumerate(zip(('p', 'r'), AMOUNTS, strict=True))
    ])


def archive_run(module, source, future, seed=42, mixed=False):
    original, previous = module.fit_predict_periodic_base, module.SEED
    module.SEED = seed
    if mixed:
        module.fit_predict_periodic_base = partial(mixed_periodic_base, original)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', 'Setting an item of incompatible dtype', FutureWarning)
            warnings.filterwarnings('ignore', 'X does not have valid feature names', UserWarning)
            raw, members, state = _trace_archived_call(module, 'v1', source, future)
    finally:
        module.SEED, module.fit_predict_periodic_base = previous, original
    return calibrate(module, future, raw, state), raw, members, state


def _tree_matrix(module, frame, training, column, horizon, feature_set):
    dates = pd.DatetimeIndex(frame['dt'])
    matrix = frame[module.TAB_FEATURES[:17]].set_axis(dates)
    if feature_set == 'calendar':
        matrix = matrix.join(calendar_features(dates))
    if feature_set == 'weeks':
        origin = dates - pd.Timedelta(days=horizon)
        cutoff = training['dt'].iat[-1]
        origin = origin.where(origin <= cutoff, cutoff) if frame is training else pd.DatetimeIndex([cutoff] * len(dates))
        matrix = matrix.join(asof_week_features(training.set_index('dt')[column], origin, dates))
    return matrix.reset_index(drop=True)


def _cat_matrix(module, matrix, frame, training, column, horizon, feature_set):
    new_features = _tree_matrix(module, frame, training, column, horizon, feature_set).iloc[:, 17:]
    return np.column_stack([matrix, new_features])


def fit_lgbm(module, training, future, column, cliff, *, early_stop=False, feature_set=None):
    horizon = len(future)
    params = dict(objective='mae', n_estimators=80, learning_rate=.05, random_state=42, verbose=-1, n_jobs=2)
    params.update(tree_parameters(len(training)))
    best = 80
    if early_stop:
        inner, valid = training.iloc[:-28], training.iloc[-28:]
        if len(inner) < 24:
            raise ValueError('Not enough pre-validation history for LightGBM early stopping')

        def score(actual, predicted):
            error = np.abs(predicted - actual) / np.maximum(actual, 1.)
            return 'cliff', float(cliff(error).mean()), True

        trial = module.lgb.LGBMRegressor(**params, metric='None')
        trial.fit(_tree_matrix(module, inner, inner, column, horizon, feature_set), inner[column],
                  eval_set=[(_tree_matrix(module, valid, inner, column, horizon, feature_set), valid[column])],
                  eval_metric=score, callbacks=[module.lgb.early_stopping(12, verbose=False)])
        best = trial.best_iteration_
    fitted = module.lgb.LGBMRegressor(**(params | {'n_estimators': best}))
    fitted.fit(_tree_matrix(module, training, training, column, horizon, feature_set), training[column])
    predicted = fitted.predict(_tree_matrix(module, future, training, column, horizon, feature_set))
    splits = int(fitted.booster_.feature_importance(importance_type='split').sum())
    return predicted, dict(iterations=best, tree_splits=splits, unique_values=len(np.unique(predicted)),
                           training_rows=len(training))


def tree_variant(module, future, raw, members, state, cliff, *, early_stop=False, feature_set=None):
    training = state['tr_trunc']
    changed, diagnostics = raw.copy(), []
    for index, (short, column) in enumerate(zip(('p', 'r'), AMOUNTS, strict=True)):
        lgbm, detail = fit_lgbm(module, training, future, column, cliff, early_stop=early_stop,
                                feature_set=feature_set)
        diagnostics.append({'target': tuple(ARCHIVE_COLUMNS)[index], **detail})
        changed[:, index] += (lgbm - members['lgbm_amount'][:, index]) / 4
        if feature_set:
            train = _cat_matrix(module, state[f'X{short}_tr'], training, training, column, len(future), feature_set)
            test = _cat_matrix(module, state[f'X{short}_tg'], future, training, column, len(future), feature_set)
            learner = module.CatBoostRegressor(loss_function='MAE', iterations=150, learning_rate=.04,
                                               depth=3, l2_leaf_reg=5, random_seed=42, verbose=False)
            learner.fit(train, state[f'z{short}_tr'])
            catboost = state[f'b{short}_tg'] * np.exp(np.clip(learner.predict(test), -.4, .4))
            changed[:, index] += (catboost - members['catboost'][:, index]) / 4
    return calibrate(module, future, changed, state), diagnostics


def forecast_variants(module, history, dates, cliff):
    source, future = archive_inputs(module, 'v1', history, dates)
    baseline, raw, members, state = archive_run(module, source, future)
    seeds = np.stack([baseline, *(archive_run(module, source, future, seed)[0] for seed in SEEDS[1:])])
    mixed, mixed_raw, mixed_members, mixed_state = archive_run(module, source, future, mixed=True)
    mixed_seeds = np.stack([mixed, *(archive_run(module, source, future, seed, mixed=True)[0] for seed in SEEDS[1:])])
    predictions = dict(v1=baseline, seed_bag=seeds.mean(axis=0), mixed_base=mixed_seeds[0],
                       seed_bag_mixed_base=mixed_seeds.mean(axis=0))
    details = [dict(model='v1', target=target, unique_values=len(np.unique(members['lgbm_amount'][:, index])),
                    training_rows=len(state['tr_trunc'])) for index, target in enumerate(ARCHIVE_COLUMNS)]
    for name, stop, features in [('lgbm_leaf12', False, None), ('lgbm_cliff_stop', True, None),
                                 ('tree_calendar', False, 'calendar'), ('tree_forward_week', False, 'weeks'),
                                 ('tree_calendar_cliff_stop', True, 'calendar'), ('tree_forward_week_cliff_stop', True, 'weeks')]:
        predictions[name], rows = tree_variant(module, future, raw, members, state, cliff, early_stop=stop,
                                                feature_set=features)
        details.extend(dict(model=name, **row) for row in rows)
    name = 'mixed_base_lgbm_leaf12'
    predictions[name], rows = tree_variant(module, future, mixed_raw, mixed_members, mixed_state, cliff)
    details.extend(dict(model=name, **row) for row in rows)
    channels = history.loc[:, list(CHANNELS)].to_numpy(dtype=float)
    if not np.isfinite(channels).all() or (channels <= 0).any() or not np.array_equal(
        channels.sum(axis=1), history['redeem'].to_numpy()
    ):
        raise ValueError('Cutoff-scoped positive consumption and transfers must add up to redemption')
    split, _, split_members, _ = archive_run(module, source.assign(**dict(zip(AMOUNTS, channels.T, strict=True))), future)
    predictions['redeem_split'] = np.column_stack([baseline[:, 0], split.sum(axis=1)])
    # Preserve the other three V1 members and the total-redemption calibration.
    for member in ('lgbm_amount', 'catboost'):
        split_raw = raw.copy()
        split_raw[:, 1] += (split_members[member].sum(axis=1) - members[member][:, 1]) / 4
        predictions[f'redeem_split_{member}'] = calibrate(module, future, split_raw, state)
    variance = pd.DataFrame({DATE_COLUMN: dates})
    for index, target in enumerate(ARCHIVE_COLUMNS):
        for name, bag in (('original_base', seeds), ('mixed_base', mixed_seeds)):
            variance[f'{target}_{name}_seed_cv'] = bag[:, :, index].std(axis=0) / bag[:, :, index].mean(axis=0)
    return predictions, details, variance, split
