"""Run paired Gemini V1 ablations, select on forward folds and audit September."""

import argparse
from functools import partial
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage3 import DEFAULT_DAILY, read_daily
from experiments.stage35_diagnostics import sha256
from experiments.stage35_ensemble import DEFAULT_ARCHIVE, load_pipeline
from experiments.stage4_models import SEEDS, forecast_variants
from src.evaluation import TARGET_WEIGHTS
from src.models.baselines import DATE_COLUMN, TARGET_COLUMNS
from src.submission import SUBMISSION_DATES, write_submission


END = pd.Timestamp('2014-08-31')
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path('data/cache/stage4')
LEDGER = ROOT / 'results/submissions/online_submissions.json'
SAMPLE = Path('Purchase Redemption Data/comp_predict_table.csv')
WEIGHTS = np.array([TARGET_WEIGHTS[target] for target in TARGET_COLUMNS])
SPECIAL = pd.to_datetime(['2014-09-01', '2014-09-06', '2014-09-07', '2014-09-08', '2014-09-09', '2014-09-28'])
ANCHORS = ('gemini_v1', 'gemini_v2', 'chuanyu_repro', 'stage3_primary', 'stage2_backup')
PARENTS = {
    'v1': (), 'seed_bag': ('v1',), 'mixed_base': ('v1',),
    'seed_bag_mixed_base': ('seed_bag', 'mixed_base'), 'lgbm_leaf12': ('v1',),
    'lgbm_cliff_stop': ('lgbm_leaf12',), 'tree_calendar': ('lgbm_leaf12',),
    'tree_forward_week': ('lgbm_leaf12',), 'tree_calendar_cliff_stop': ('lgbm_cliff_stop',),
    'tree_forward_week_cliff_stop': ('lgbm_cliff_stop',), 'mixed_base_lgbm_leaf12': ('mixed_base', 'lgbm_leaf12'),
    'redeem_split': ('v1',), 'redeem_split_lgbm_amount': ('v1',), 'redeem_split_catboost': ('v1',),
}


def fold_windows():
    starts = pd.date_range('2014-05-01', '2014-08-01', freq='MS')
    months = {f'month_{day:%Y-%m}': ('month', pd.date_range(day, day + pd.offsets.MonthEnd())) for day in starts}
    last = END - pd.Timedelta(days=29)
    weekly = {f'weekly_{day:%Y-%m-%d}': ('weekly', pd.date_range(day, periods=30))
              for day in pd.date_range(end=last, periods=7, freq='7D')}
    return months | weekly


def cliff_points(error):
    values = np.asarray(error)
    return np.where(values <= .30, 10 * np.exp(-values / .25), 0.)


def summarize_fold(actual, forecast):
    if actual.shape != forecast.shape or actual.ndim != 2 or actual.shape[1] != 2:
        raise ValueError('Provide aligned purchase and redemption arrays')
    if not np.isfinite(actual).all() or not np.isfinite(forecast).all() or (actual <= 0).any() or (forecast < 0).any():
        raise ValueError('Metrics require positive actuals and finite nonnegative forecasts')
    error = np.abs(forecast - actual) / actual
    bias = forecast.sum(axis=0) / actual.sum(axis=0) - 1
    bad = (error > .30).mean(axis=0)
    score = cliff_points(error).mean(axis=0)
    linear = (10 * (1 - error / .30).clip(min=0)).mean(axis=0)
    return dict(cliff=float(30 * (score @ WEIGHTS)), linear_cliff=float(30 * (linear @ WEIGHTS)),
                weighted_mape=float(error.mean(axis=0) @ WEIGHTS), bad_day_rate=float(bad @ WEIGHTS),
                purchase_bias=bias[0], redeem_bias=bias[1], purchase_bad_day=bad[0], redeem_bad_day=bad[1],
                purchase_cliff=30 * score[0], redeem_cliff=30 * score[1])


def passes_history(row, reference):
    return (not row['has_systematic_underprediction'] and all(
        row[f'cliff_{family}'] > reference[f'cliff_{family}'] + 1e-9
        and row[f'bad_day_rate_{family}'] < reference[f'bad_day_rate_{family}'] - 1e-9
        for family in ('month', 'weekly')
    ))


def summarize_models(metrics, parents):
    rows = {}
    for name, values in metrics.groupby('model', sort=False):
        row = {}
        for family, folds in values.groupby('family'):
            for metric in ('cliff', 'linear_cliff', 'weighted_mape', 'bad_day_rate', 'purchase_bias', 'redeem_bias',
                           'purchase_cliff', 'redeem_cliff'):
                row[f'{metric}_{family}'] = folds[metric].mean()
        monthly = values.loc[values['family'].eq('month'), ['purchase_bias', 'redeem_bias']]
        counts = monthly.lt(-.04).sum()
        row.update(purchase_months_below_floor=int(counts['purchase_bias']), redeem_months_below_floor=int(counts['redeem_bias']),
                   worst_purchase_month_bias=monthly['purchase_bias'].min(), worst_redeem_month_bias=monthly['redeem_bias'].min(),
                   has_systematic_underprediction=bool(counts.ge(2).any() or monthly.mean().lt(-.04).any()))
        rows[name] = row
    for name, row in rows.items():
        row['passes_v1'] = passes_history(row, rows['v1'])
        row['passes_parent_control'] = bool(parents[name]) and all(
            passes_history(row, rows[parent]) for parent in parents[name]
        )
    return pd.DataFrame.from_dict(rows, orient='index').rename_axis('model')


def september_audit(forecast, reference):
    signed = forecast / reference - 1
    special = SUBMISSION_DATES.isin(SPECIAL)
    frame = pd.DataFrame({DATE_COLUMN: SUBMISSION_DATES, 'special_day': special})
    summary = {'mean_in_band': bool(((forecast.mean(axis=0) >= 260e6) & (forecast.mean(axis=0) <= 266e6)).all()),
               'special_days_under_limit': bool((np.abs(signed[special]) <= .15).all())}
    for i, target in enumerate(TARGET_COLUMNS):
        frame[f'{target}_predicted'] = forecast[:, i]
        frame[f'{target}_v1_scored'] = reference[:, i]
        frame[f'{target}_relative_delta'] = signed[:, i]
        frame[f'{target}_day_over_day'] = pd.Series(forecast[:, i]).pct_change()
        frame[f'{target}_v1_day_over_day'] = pd.Series(reference[:, i]).pct_change()
        summary[f'{target}_mean_cents'] = forecast[:, i].mean()
        summary[f'{target}_max_relative_delta'] = np.abs(signed[:, i]).max()
        summary[f'{target}_max_delta_date'] = str(SUBMISSION_DATES[np.argmax(np.abs(signed[:, i]))].date())
        summary[f'{target}_max_special_delta'] = np.abs(signed[special, i]).max()
    return summary, frame


def _read_anchor(path):
    frame = pd.read_csv(path, header=None, names=[DATE_COLUMN, *TARGET_COLUMNS], dtype={DATE_COLUMN: str})
    if not pd.DatetimeIndex(pd.to_datetime(frame[DATE_COLUMN], format='%Y%m%d')).equals(SUBMISSION_DATES):
        raise ValueError(f'Unexpected dates in online anchor: {path}')
    values = frame[list(TARGET_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f'Unexpected values in online anchor: {path}')
    return values


def load_anchors(ledger, archive):
    entries = {row['id']: row for row in json.loads(ledger.read_text(encoding='utf-8'))['submissions']}
    anchors, status = {}, []
    for name in ANCHORS:
        entry = entries.get(name)
        if entry is None:
            if name != 'chuanyu_repro':
                raise ValueError(f'Missing required online ledger entry: {name}')
            status.append({'anchor': name, 'online_score': 127.5714, 'status': 'reported_in_request_no_scored_file'})
            continue
        path = Path(entry['csv_path'])
        path = archive.joinpath(*path.parts[1:]) if entry.get('artifact_location') == 'local_archive' else ROOT / path
        if not path.is_file() or sha256(path) != entry['csv_sha256']:
            raise ValueError(f'Missing or mismatched online anchor: {name}: {path}')
        anchors[name] = _read_anchor(path)
        status.append({'anchor': name, 'online_score': entry['online']['score'], 'status': 'file_verified',
                       'sha256': entry['csv_sha256']})
    return anchors, status


def anchor_distances(forecast, anchors):
    special = SUBMISSION_DATES.isin(SPECIAL)
    for name, points in anchors.items():
        delta = np.log(forecast / points)
        yield dict(anchor=name, weighted_log_rmse=float(np.sqrt(np.square(delta).mean(axis=0) @ WEIGHTS)),
                   special_weighted_log_rmse=float(np.sqrt(np.square(delta[special]).mean(axis=0) @ WEIGHTS)))


def _model_metrics(folds, sets):
    return pd.DataFrame([{'fold': name, 'family': family, 'cutoff': dates[0] - pd.Timedelta(days=1), 'model': model,
                          **summarize_fold(actual, values)}
                         for name, (family, dates, actual, predictions) in folds.items()
                         for model, values in predictions.items() if model in sets])


def _blend_with_v1(predicted, share):
    baseline = predicted['v1']
    return {f'{name}_blend{int(share * 100)}': (1 - share) * baseline + share * values
            for name, values in predicted.items() if name != 'v1'}


def run_experiments(daily_path, archive, output, ledger, sample):
    import torch

    torch.set_num_threads(2)
    module = load_pipeline(archive, 'v1')
    module.CatBoostRegressor = partial(module.CatBoostRegressor, allow_writing_files=False, thread_count=2)
    daily = read_daily(daily_path, END)
    daily_index = daily.set_index(DATE_COLUMN)
    output.mkdir(parents=True, exist_ok=False)
    folds, trees, seed_rows, channel_rows = {}, [], [], []
    for name, (family, dates) in fold_windows().items():
        print(name, flush=True)
        history = daily.loc[daily[DATE_COLUMN].lt(dates[0])].reset_index(drop=True)
        models, details, variability, channels = forecast_variants(module, history, dates, cliff_points)
        actual = daily_index.loc[dates, list(TARGET_COLUMNS)].to_numpy(dtype=float)
        folds[name] = (family, dates, actual, models)
        trees.extend(dict(fold=name, **row) for row in details)
        seed_rows.append(variability.assign(fold=name))
        channel_rows.append(pd.DataFrame({DATE_COLUMN: dates, 'fold': name, 'consume_prediction': channels[:, 0],
                                         'transfer_prediction': channels[:, 1]}))
        pd.DataFrame(trees).to_csv(output / 'tree_diagnostics.csv', index=False)
        _model_metrics(folds, PARENTS).to_csv(output / 'fold_metrics.csv', index=False)

    parents = PARENTS.copy()
    # Evaluate a fixed shrinkage family. It is a single change to the V1 weight for each paired model.
    for name in PARENTS:
        if name == 'v1':
            continue
        for share in (25, 50):
            parents[f'{name}_blend{share}'] = ('v1',)
    for _, _, _, predictions in folds.values():
        for share in (.25, .50):
            predictions.update({name: values for name, values in _blend_with_v1(predictions, share).items()
                                if name in parents})
    metrics = _model_metrics(folds, parents)
    historical = summarize_models(metrics, parents)
    pd.concat(seed_rows).to_csv(output / 'seed_variability.csv', index=False)
    pd.concat(channel_rows).to_csv(output / 'channel_predictions.csv', index=False)
    metrics.to_csv(output / 'fold_metrics.csv', index=False)
    pd.concat([pd.DataFrame({DATE_COLUMN: dates, 'fold': key, 'model': name,
                            **{f'{target}_actual': actual[:, index] for index, target in enumerate(TARGET_COLUMNS)},
                            **{f'{target}_prediction': estimate[:, index] for index, target in enumerate(TARGET_COLUMNS)}})
               for key, (_, dates, actual, estimates) in folds.items() for name, estimate in estimates.items()]
              ).to_csv(output / 'daily_backtest.csv', index=False)

    # September and the online ledger are read only after every historical score is frozen.
    historical.to_csv(output / 'ablation_summary.csv')
    print('September', flush=True)
    models, details, _, _ = forecast_variants(module, daily, SUBMISSION_DATES, cliff_points)
    tree_audit = pd.DataFrame([*trees, *(dict(fold='september', **row) for row in details)])
    tree_audit.to_csv(output / 'tree_diagnostics.csv', index=False)
    for share in (.25, .50):
        models.update({name: values for name, values in _blend_with_v1(models, share).items() if name in parents})
    anchors, anchor_status = load_anchors(ledger, archive)
    summaries, audits, distances = [], [], []
    for name, forecast in models.items():
        summary, audit = september_audit(forecast, anchors['gemini_v1'])
        summaries.append(dict(model=name, **summary))
        audits.append(audit.assign(model=name))
        distances.extend(dict(model=name, **row) for row in anchor_distances(forecast, anchors))
    september = pd.DataFrame(summaries).set_index('model')
    results = historical.join(september)
    stagnant = set(tree_audit.loc[tree_audit['unique_values'].le(1) | tree_audit['tree_splits'].eq(0), 'model'])
    results['tree_varies'] = [name.split('_blend', maxsplit=1)[0] not in stagnant for name in results.index]
    results.to_csv(output / 'selection_audit.csv')
    pd.concat(audits).to_csv(output / 'september_daily_audit.csv', index=False)
    pd.DataFrame(distances).to_csv(output / 'online_anchor_distances.csv', index=False)
    ranked = results.loc[results['passes_v1'] & results['passes_parent_control']
                         & results['mean_in_band'] & results['special_days_under_limit'] & results['tree_varies']].copy()
    ranked['history_rank'] = (ranked['cliff_month'] + ranked['cliff_weekly']) / 2
    ranked = ranked.sort_values('history_rank', ascending=False, kind='stable')
    is_split = ranked.index.str.startswith('redeem_split')
    selected, files = [], {}
    for pool in (ranked.loc[~is_split], ranked.loc[is_split]):
        if pool.empty:
            continue
        name = pool.index[0]
        selected.append(name)
        values = pd.DataFrame(models[name], columns=list(TARGET_COLUMNS)).assign(**{DATE_COLUMN: SUBMISSION_DATES})
        path = write_submission(values, output / 'submissions' / f'{name}.csv', sample)
        files[name] = dict(path=path.name, sha256=sha256(path))

    manifest = dict(training_sha256=sha256(daily_path), archive_sha256=sha256(Path(module.__file__)), seeds=SEEDS,
                    source_sha256={path.name: sha256(path) for path in (Path(__file__), Path(__file__).with_name('stage4_models.py'))},
                    proxy='30 * mean(0.45*P_score + 0.55*R_score); 10*exp(-e/0.25) for e<=0.30, zero otherwise',
                    historical_windows={name: [str(dates[0].date()), str(dates[-1].date())]
                                        for name, (_, dates) in fold_windows().items()}, parents=parents,
                    repo_anchors=anchor_status, selected=selected, files=files,
                    dependencies={name: version(name) for name in ('numpy', 'pandas', 'lightgbm', 'catboost', 'torch')})
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'{len(metrics)} scores, {len(selected)} candidates passed release gates', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--daily', type=Path, default=DEFAULT_DAILY)
    parser.add_argument('--archive', type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--ledger', type=Path, default=LEDGER)
    parser.add_argument('--sample', type=Path, default=SAMPLE)
    args = parser.parse_args()
    run_experiments(args.daily, args.archive, args.output, args.ledger, args.sample)


if __name__ == '__main__':
    main()
