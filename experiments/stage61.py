"""Backtest local TabPFN-TS on the Stage 5.2 forecast origins."""

import argparse
import hashlib
import os
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.stage3 import read_daily
from experiments.stage4 import END, ROOT, SAMPLE, fold_windows, sha256, summarize_fold
from experiments.stage52 import columns, member_matrix
from src.data.reference import daily_panel, load_ledger
from src.data.inputs import BALANCE_FILE
from src.features.calendar import build_calendar
from src.features.multistep import FEATURE_GROUPS, build_examples
from src.models.baselines import DATE_COLUMN, TARGET_COLUMNS
from src.models.reference import forecast_users
from src.models.tabpfn_ts import CHECKPOINT_SHA256, LocalForecast
from src.submission import SUBMISSION_DATES, write_submission


DAY = pd.Timedelta(days=1)
TARGETS = list(TARGET_COLUMNS)
DEVELOPMENT_END = pd.Timestamp('2014-07-31')
CALENDAR = tuple(c for c in FEATURE_GROUPS['calendar'] if c != 'horizon_day' and not c.startswith('weekday_'))
LAGS = ('horizon_day', *FEATURE_GROUPS['lags'])
TEMPORAL = (*CALENDAR, *LAGS, *FEATURE_GROUPS['rolling'], *FEATURE_GROUPS['trend'])
BALANCE = ('balance_7_to_28',)
BUSINESS = FEATURE_GROUPS['business']
CHANNELS = BUSINESS[:2]
USERS = BUSINESS[2:]
FINANCIAL = FEATURE_GROUPS['external']


@dataclass(frozen=True)
class Config:
    features: tuple[str, ...] = ()
    window: int | None = 180
    split: bool = False
    grouped: bool = False
    per_capita: bool = False
    residual: bool = False
    estimators: int = 8
    point: str = 'median'


DIRECT = Config(features=CALENDAR)
HISTORY = Config(features=TEMPORAL)
OPTIONS = {
    'official': Config(window=None),
    'official_180': Config(),
    'calendar': DIRECT,
    'calendar_lags': replace(DIRECT, features=(*CALENDAR, *LAGS)),
    'calendar_rolling': replace(DIRECT, features=(*CALENDAR, *LAGS, *FEATURE_GROUPS['rolling'])),
    'history': HISTORY,
    'channels': replace(HISTORY, features=(*TEMPORAL, *CHANNELS)),
    'users': replace(HISTORY, features=(*TEMPORAL, *USERS)),
    'balance': replace(HISTORY, features=(*TEMPORAL, *BALANCE)),
    'financial': replace(HISTORY, features=(*TEMPORAL, *FINANCIAL)),
    'all_covariates': replace(HISTORY, features=(*TEMPORAL, *BUSINESS, *BALANCE, *FINANCIAL)),
    'split_redeem': replace(DIRECT, split=True),
    'groups': replace(DIRECT, grouped=True),
    'per_capita': replace(DIRECT, per_capita=True),
    'groups_split': replace(DIRECT, grouped=True, split=True),
    'groups_split_per_capita': replace(DIRECT, grouped=True, split=True, per_capita=True),
    'history_route_residual': replace(HISTORY, residual=True),
}
PARENTS = {
    'official_180': 'official', 'calendar': 'official_180', 'calendar_lags': 'calendar',
    'calendar_rolling': 'calendar_lags', 'history': 'calendar_rolling',
    **dict.fromkeys(('channels', 'users', 'balance', 'financial', 'all_covariates', 'history_route_residual'), 'history'),
    **dict.fromkeys(('split_redeem', 'groups', 'per_capita'), 'calendar'),
    'groups_split': 'groups', 'groups_split_per_capita': 'groups_split',
}


def historical_keys(dates):
    # One example per labeled date, with leads spread evenly over 1–31 days.
    if len(dates) < 85:
        raise ValueError('Origin features require at least 84 days before a labeled date')
    leads = (np.arange(len(dates)) * 13) % 31 + 1
    origins = dates - pd.to_timedelta(leads, unit='D')
    available = origins >= dates[83]
    return pd.DataFrame({'origin': origins[available]}, index=dates[available])


def origin_examples(daily, origins):
    observed = daily.loc[daily[DATE_COLUMN].le(max(origins))]
    examples = build_examples(observed, origins)
    balance = observed.set_index(DATE_COLUMN)['tBalance_mean'].astype(float)
    ratio = balance.rolling(7).mean().div(balance.rolling(28).mean().clip(lower=1))
    return examples.assign(balance_7_to_28=examples.origin.map(ratio))


def restore_residual(rows, target, log_ratio):
    # Stage 3's frozen ordinary-day residual strength and maximum adjustment.
    multiplier = np.exp(np.clip(.35 * log_ratio, np.log(.8), np.log(1.2)))
    return rows[f'stat_route_special_{target}'].to_numpy() * np.where(rows.is_ordinary, multiplier, 1.)


def forecast_rows(fold, family, dates, name, actual, forecast):
    if not actual.index.equals(dates) or not forecast.index.equals(dates):
        raise ValueError(f'Actual and forecast dates must be aligned for {fold} / {name}')
    return forecast[TARGETS].join(actual[TARGETS], rsuffix='_actual').rename_axis(DATE_COLUMN).assign(
        model=name, fold=fold, family=family, origin=dates[0] - DAY, horizon_day=np.arange(1, len(dates) + 1),
    ).reset_index()


def score(rows):
    actual = rows[[f'{target}_actual' for target in TARGETS]].to_numpy()
    prediction = rows[TARGETS].to_numpy()
    metrics = summarize_fold(actual, prediction)
    error = abs(prediction / actual - 1)
    for i, target in enumerate(TARGETS):
        metrics[f'{target}_mape'] = error[:, i].mean()
        metrics[f'{target}_linear_cliff'] = 300 * np.maximum(1 - error[:, i] / .30, 0).mean()
    return metrics


def reference_predictions(members_path, daily, windows):
    members = pd.read_csv(members_path, parse_dates=['date'])
    stage52 = ROOT / 'results/metrics/stage52'
    weights = pd.read_csv(stage52 / 'weights.csv').query("policy == 'masked_equal' and target == 'purchase'")
    factors = weights.set_index('fold', verify_integrity=True).multiplier
    champion = pd.read_csv(ROOT / 'results/metrics/reference_repair/daily_backtest.csv', parse_dates=[DATE_COLUMN])
    published = pd.concat([
        pd.read_csv(stage52 / 'fold_metrics.csv').query("model == 'v1'"),
        pd.read_csv(stage52 / 'hybrid_fold_metrics.csv'),
        pd.read_csv(ROOT / 'results/metrics/reference_repair/fold_metrics.csv').query("model in ('original', 'repair_recent28_amount_scale_purchase')"),
    ]).set_index(['model', 'fold'], verify_integrity=True)
    rows = []
    for fold, (family, dates) in windows.items():
        actual = daily.loc[dates, TARGETS]
        frame = members.loc[members.fold.eq(fold)].set_index('date', verify_integrity=True).sort_index()
        if not frame.index.equals(dates) or not frame.family.eq(family).all():
            raise ValueError(f'Stage 5.2 member cache does not match {fold}')
        np.testing.assert_array_equal(frame[columns('actual')], actual)
        v1 = member_matrix(frame, 'minisofts').mean(axis=-1)
        masked = member_matrix(frame, 'soft_masked').mean(axis=-1)
        predictions = {
            'v1': pd.DataFrame(v1, index=dates, columns=TARGETS),
            'masked_p_v1_r_hybrid': pd.DataFrame(np.c_[masked[:, 0] * factors.at[fold], v1[:, 1]],
                                               index=dates, columns=TARGETS),
        }
        for source in ('original', 'repair_recent28_amount_scale_purchase'):
            stored = champion.loc[champion.fold.eq(fold) & champion.model.eq(source)].set_index(DATE_COLUMN)
            if not stored.index.equals(dates):
                raise ValueError(f'ReferenceBaseline cache does not match {fold} / {source}')
            np.testing.assert_array_equal(stored[[f'{target}_actual' for target in TARGETS]], actual)
            predictions[source] = stored[TARGETS]
        names = {'v1': 'gemini_v1', 'masked_p_v1_r_hybrid': 'stage52', 'original': 'champion_original',
                 'repair_recent28_amount_scale_purchase': 'champion_baseline'}
        for source, prediction in predictions.items():
            result = forecast_rows(fold, family, dates, names[source], actual, prediction)
            expected = published.loc[(source, fold)]
            observed = score(result)
            metrics = ['cliff', 'weighted_mape', 'bad_day_rate', 'purchase_cliff', 'redeem_cliff']
            # Stage 5.2 stored calibration factors at 9 decimals and champion amounts at 4 decimals.
            np.testing.assert_allclose([observed[k] for k in metrics], expected[metrics].astype(float),
                                       atol=5e-7, rtol=0, err_msg=f'{source} / {fold}')
            rows.append(result)
    return rows


def predict_window(model, config, panels, history_features, future_features, dates, prepared, predictions):
    cutoff = dates[0] - DAY
    targets = ('purchase', 'consume', 'transfer') if config.split else TARGETS
    total = pd.DataFrame(0., index=dates, columns=TARGETS)
    columns_ = list(config.features)
    needs_origin = bool(set(config.features).difference(CALENDAR)) or config.residual
    panel = panels[config.grouped]
    for segment, frame in panel.groupby(level='segment', sort=False):
        history = frame.droplevel('segment').loc[:cutoff]
        if config.window:
            history = history.tail(config.window)
        if needs_origin:
            history = history.loc[history_features.loc[history.index, 'origin'].notna()]
        future = future_features.loc[:, columns_]
        extra = history_features.reindex(history.index)[columns_]
        counts = forecast_users(frame.droplevel('segment').users, dates) if config.per_capita else 1.
        for target in targets:
            y = history[target].astype(float)
            if config.per_capita:
                y = y.div(history.users.where(history.users > 0)).fillna(0.)
            key = (segment, target, config.per_capita, y.index[0])
            if key not in prepared:
                prepared[key] = model.prepare(y, dates)
            label = y
            if config.residual:
                base = history_features.loc[y.index, f'stat_route_special_{target}'].clip(lower=1.)
                label = np.log(y.clip(lower=1.) / base)
            prediction_key = (key, config.features, config.residual, config.estimators, config.point)
            if prediction_key not in predictions:
                predictions[prediction_key] = model.predict(prepared[key], extra, future, label,
                                                            config.estimators, config.point)
            values = predictions[prediction_key]
            if config.residual:
                values = restore_residual(future_features, target, values)
            output = 'redeem' if target in ('consume', 'transfer') else target
            total[output] += np.maximum(values, 0.) * counts
    return total


def evaluate(model, options, contexts, windows, cache):
    rows = []
    for fold, (family, dates) in windows.items():
        panels, observed, future, actual = contexts[fold]
        prepared = {}
        predictions = {}
        start = perf_counter()
        for name, config in options.items():
            key = hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode()).hexdigest()[:24]
            path = cache / f'{fold}_{key}.parquet'
            if path.exists():
                forecast = pd.read_parquet(path)
            else:
                forecast = predict_window(model, config, panels, observed, future, dates, prepared, predictions)
                temp = path.with_suffix(f'.{os.getpid()}.tmp')
                forecast.to_parquet(temp)
                temp.replace(path)
            rows.append(forecast_rows(fold, family, dates, name, actual, forecast))
        print(f'{fold}: {len(options)} candidates in {perf_counter() - start:.1f}s', flush=True)
    return rows


def fold_metrics(rows):
    return pd.DataFrame([dict(model=r.model.iat[0], fold=r.fold.iat[0], family=r.family.iat[0],
                              forecast_end=r[DATE_COLUMN].iat[-1], **score(r)) for r in rows])


def development_rank(metrics):
    development = metrics.loc[metrics.forecast_end.le(DEVELOPMENT_END)]
    return development.groupby(['model', 'family']).cliff.mean().groupby('model').mean().sort_values(
        ascending=False, kind='stable')


def context(daily, ledger, keys, examples, dates):
    cutoff = dates[0] - DAY
    panels = {grouped: daily_panel(ledger, cutoff, grouped=grouped) for grouped in (False, True)}
    actual = daily.set_index(DATE_COLUMN)[TARGETS]
    np.testing.assert_array_equal(panels[False].droplevel('segment')[TARGETS], actual.loc[:cutoff, TARGETS])
    selected = keys.loc[:cutoff].reset_index()
    observed = selected.merge(examples, on=['origin', DATE_COLUMN], how='left', validate='one_to_one')
    if observed.horizon_day.isna().any():
        raise ValueError('A historical target is missing its origin features')
    observed = observed.set_index(DATE_COLUMN).reindex(actual.loc[:cutoff].index)
    # Calendar-only variants can also use the first days before the origin feature warmup.
    calendar = build_calendar(observed.index[0], cutoff).set_index(DATE_COLUMN)
    calendar['is_near_month_end'] = calendar.index.days_in_month - calendar.index.day < 3
    observed[list(CALENDAR)] = calendar[list(CALENDAR)].astype(int)
    future = examples.loc[examples.origin.eq(cutoff)].set_index(DATE_COLUMN).loc[dates]
    return panels, observed, future, actual.reindex(dates)


def summarize_ablation(metrics, parents):
    keys = ['fold', 'family', 'forecast_end']
    measures = ['cliff', 'linear_cliff', 'weighted_mape', 'bad_day_rate',
                'purchase_cliff', 'redeem_cliff', 'purchase_mape', 'redeem_mape']
    records = []
    for model, parent in parents.items():
        candidate = metrics.loc[metrics.model.eq(model)].set_index(keys)[measures]
        control = metrics.loc[metrics.model.eq(parent)].set_index(keys)[measures]
        if not candidate.index.equals(control.index):
            raise ValueError(f'Ablation folds differ for {model} / {parent}')
        delta = candidate.sub(control).reset_index()
        records.append(delta.assign(model=model, parent=parent))
    return pd.concat(records, ignore_index=True)


def run(daily_path, raw, members, checkpoint, output, submission):
    import torch

    if sha256(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError('Checkpoint SHA256 differs from the pinned Prior Labs v2 regression weights')
    start = perf_counter()
    model = LocalForecast(checkpoint)
    sources = [*sorted((ROOT / 'src').rglob('*.py')), *sorted((ROOT / 'experiments').glob('*.py')),
               *sorted((ROOT / 'configs').glob('*.json')), daily_path, raw / BALANCE_FILE, checkpoint]
    signature = [sha256(path) for path in sources] + [version(p) for p in
                 ('torch', 'tabpfn', 'tabpfn-time-series', 'numpy', 'pandas', 'gluonts', 'scikit-learn', 'scipy')]
    signature.append(torch.cuda.get_device_name())
    cache = ROOT / 'data/cache/stage61' / hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    daily = read_daily(daily_path, END)
    windows = fold_windows()
    indexed = daily.set_index(DATE_COLUMN)
    rows = reference_predictions(members, indexed, windows)
    ledger, raw_daily = load_ledger(raw)
    np.testing.assert_array_equal(raw_daily[TARGETS], indexed[TARGETS])
    keys = historical_keys(indexed.index)
    deployment = ('deploy', SUBMISSION_DATES)
    all_windows = {**windows, 'september': deployment}
    origins = pd.DatetimeIndex([*keys.origin, *(dates[0] - DAY for _, dates in all_windows.values())]).unique()
    examples = origin_examples(daily, origins)
    contexts = {fold: context(daily, ledger, keys, examples, dates) for fold, (_, dates) in all_windows.items()}

    for fold, (family, dates) in windows.items():
        _, _, future, actual = contexts[fold]
        base = future[[f'stat_route_special_{target}' for target in TARGETS]].set_axis(TARGETS, axis=1)
        rows.append(forecast_rows(fold, family, dates, 'route_special', actual, base))
    rows += evaluate(model, OPTIONS, contexts, windows, cache)
    metrics = fold_metrics(rows)
    # Tune only the leading candidate on windows that had fully matured by July 31.
    parent = development_rank(metrics.loc[metrics.model.isin(OPTIONS)]).index[0]
    option = OPTIONS[parent]
    tuning = {f'{parent}_{days or "full"}': replace(option, window=days)
              for days in (90, 120, 180, 240, None) if days != option.window}
    tuning[f'{parent}_ensemble4'] = replace(option, estimators=4)
    tuning[f'{parent}_ensemble16'] = replace(option, estimators=16)
    tuning[f'{parent}_mean'] = replace(option, point='mean')
    tuning = {k: v for k, v in tuning.items() if v not in OPTIONS.values()}
    print(f'Tuning {parent}: {list(tuning)}', flush=True)
    rows += evaluate(model, tuning, contexts, windows, cache)
    metrics = fold_metrics(rows)
    rank = development_rank(metrics)
    candidates = OPTIONS | tuning
    best = rank.loc[rank.index.isin(candidates)].index[0]
    september = evaluate(model, {best: candidates[best]}, contexts, {'september': deployment}, cache)[0]

    output.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(output / 'daily_predictions.csv', index=False, float_format='%.8f')
    metrics.to_csv(output / 'fold_metrics.csv', index=False, float_format='%.9f')
    summary = metrics.drop(columns='forecast_end').groupby(['model', 'family']).mean(numeric_only=True)
    summary.join(rank.rename('development_cliff'), on='model').to_csv(output / 'summary.csv', float_format='%.9f')
    summarize_ablation(metrics, PARENTS | dict.fromkeys(tuning, parent)).to_csv(
        output / 'ablation.csv', index=False, float_format='%.9f')
    write_submission(september, submission, raw / SAMPLE.name)
    manifest = {
        'best': best, 'best_config': asdict(candidates[best]), 'selection_cutoff': str(DEVELOPMENT_END.date()),
        'selection_rule': 'mean of month and weekly mean cliff on windows fully ended by cutoff',
        'tuning_parent': parent, 'candidates': {name: asdict(c) for name, c in candidates.items()},
        'development_cliff': rank.to_dict(), 'device': torch.cuda.get_device_name(0), 'cuda': torch.version.cuda,
        'versions': {package: version(package) for package in (
            'torch', 'tabpfn', 'tabpfn-time-series', 'pandas', 'numpy', 'scipy', 'scikit-learn', 'gluonts', 'statsmodels',
        )},
        'checkpoint_sha256': CHECKPOINT_SHA256, 'daily_sha256': sha256(daily_path),
        'raw_ledger_sha256': sha256(raw / BALANCE_FILE), 'reference_members_sha256': sha256(members),
        'submission_sha256': sha256(submission), 'peak_cuda_allocated_mib': round(torch.cuda.max_memory_allocated() / 2**20, 1),
        'elapsed_seconds': round(perf_counter() - start, 1),
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'Selected {best}, development cliff {rank[best]:.2f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--daily', type=Path, default=Path('data/processed/daily.parquet'))
    parser.add_argument('--raw', type=Path, default=SAMPLE.parent)
    parser.add_argument('--members', type=Path, default=Path('data/cache/stage52_members_v2.csv'))
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/metrics/stage61')
    parser.add_argument('--submission', type=Path, default=ROOT / 'results/submissions/stage61/tabpfn_ts.csv')
    args = parser.parse_args()
    run(args.daily, args.raw, args.members, args.checkpoint, args.output, args.submission)


if __name__ == '__main__':
    main()
