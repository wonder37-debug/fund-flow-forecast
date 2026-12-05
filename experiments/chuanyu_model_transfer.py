"""Matched, per-target transfer of Chuanyu calendar and periodic-rate features."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from experiments.chuanyu_optimization import load_reference_daily_backtests, validate_actuals
from experiments.stage4 import ROOT, fold_windows
from src.features.multistep import FEATURE_GROUPS, build_examples
from src.models.chuanyu_optimized import (
    PURCHASE_FEATURES_24_CLEAN, REDEEM_FEATURES_19_CLEAN, build_clean_causal_chuanyu_features,
)
from src.models.chuanyu_reconstructed import (
    P_COL, R_COL, PURCHASE_FEATURES_24, REDEEM_FEATURES_19, ChuanyuConfig, predict_chuanyu_window,
)
from src.models.tabpfn_ts import CHECKPOINT_SHA256

CONFIG = json.loads((ROOT / 'configs/chuanyu_model_transfer.json').read_text(encoding='utf-8'))
CACHE = ROOT / 'data/cache/chuanyu_transfer'
OUT = ROOT / 'results/metrics/chuanyu_model_transfer'
SUB = ROOT / 'results/submissions/chuanyu_model_transfer'
CHAMP = ROOT / 'results/submissions/chuanyu_optimization/chuanyuP_stage52R_hybrid.csv'
TARGETS = {'purchase': P_COL, 'redeem': R_COL}
WINDOWS = fold_windows() | {'september': ('deploy', pd.date_range('2014-09-01', periods=30))}
DAY = pd.Timedelta(days=1)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feature_columns(target, group):
    old = ['s3_' + c for cols in FEATURE_GROUPS.values() for c in cols]
    orig, clean = ((PURCHASE_FEATURES_24, PURCHASE_FEATURES_24_CLEAN) if target == 'purchase'
                   else (REDEEM_FEATURES_19, REDEEM_FEATURES_19_CLEAN))
    return {'stage3': old, 'original': list(orig), 'clean': list(clean),
            'combined': list(dict.fromkeys([*orig, *clean, *old]))}[group]


def features(history, dates):
    origin = dates[0] - DAY
    past = history.loc[history.report_date <= origin]
    labels = past.set_index('report_date')[[P_COL, R_COL]]
    chuanyu = build_clean_causal_chuanyu_features(labels, cutoff=origin, feature_start=CONFIG['feature_start'])
    stage3 = build_examples(past, [origin], max_horizon=len(dates)).set_index('report_date')
    if not stage3.index.equals(dates):
        raise ValueError('Stage 3 dates differ from requested horizon')
    columns = list(dict.fromkeys(c for cols in FEATURE_GROUPS.values() for c in cols))
    frame = stage3[columns].add_prefix('s3_').join(chuanyu.drop(columns=[P_COL, R_COL]).loc[dates])
    used = list(dict.fromkeys(feature_columns('purchase', 'combined') + feature_columns('redeem', 'combined')))
    result = frame[used].astype(float)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError('Non-finite point-in-time feature')
    return result


def prepare():
    path = ROOT / 'data/processed/daily.parquet'
    history = pd.read_parquet(path).sort_values('report_date')
    labels = history.set_index('report_date')[[P_COL, R_COL]]
    refs = load_reference_daily_backtests()
    validate_actuals(labels, refs['chuanyu_ols'])
    if digest(CHAMP) != CONFIG['champion_sha256']:
        raise ValueError('Champion fingerprint changed')
    sep = pd.read_csv(CHAMP, header=None, names=['date', 'purchase', 'redeem'], float_precision='round_trip')
    opt = pd.read_csv(ROOT / 'results/metrics/chuanyu_optimization/daily_backtest.csv',
                      parse_dates=['report_date']).query("model == 'CD_chuanyu_opt_clean'")
    validate_actuals(labels, opt)
    opt_sep = pd.read_csv(ROOT / 'results/submissions/chuanyu_optimization/cand3_chuanyu_opt_clean_standalone.csv',
                          header=None, names=['date', 'purchase', 'redeem'], float_precision='round_trip')
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    # One training row per target date, anchored at the previous month end.
    monthly = []
    for start in pd.date_range(CONFIG['train_start'], '2014-08-01', freq='MS'):
        dates = pd.date_range(start, start + pd.offsets.MonthEnd())
        monthly.append(features(history, dates).join(labels.loc[dates]))
    training = pd.concat(monthly)
    training.to_parquet(CACHE / 'train.parquet')
    rows = []
    for fold, (_, dates) in WINDOWS.items():
        cutoff = dates[0] - DAY
        features(history, dates).to_parquet(CACHE / f'{fold}.parquet')
        fit = predict_chuanyu_window(labels.loc[:cutoff], cutoff=cutoff, pred_dates=dates,
                                     config=ChuanyuConfig(name='archive_check'))
        for target, col in TARGETS.items():
            if fold == 'september':
                if sep.date.astype(str).tolist() != dates.strftime('%Y%m%d').tolist() or not sep.date.equals(opt_sep.date):
                    raise ValueError('Misaligned September controls')
                optimized = opt_sep[target]
                anchor = sep[target].to_numpy()
                actual = np.full(len(dates), np.nan)
                reference = pd.read_csv(ROOT / 'results/submissions/chuanyu_reconstructed/chuanyu_reconstructed.csv',
                                        header=None, float_precision='round_trip')[1 if target == 'purchase' else 2]
            else:
                ols = refs['chuanyu_ols'].query('fold == @fold').set_index('report_date').loc[dates]
                reference = ols[target]
                optimized = opt.query('fold == @fold').set_index('report_date').loc[dates, target]
                anchor = (ols[target] if target == 'purchase' else
                          refs['stage52'].query('fold == @fold').set_index('report_date').loc[dates, target])
                actual = labels.loc[dates, col]
            rows.append(pd.DataFrame(dict(fold=fold, date=dates, target=target, actual=np.asarray(actual),
                                          anchor=np.asarray(anchor), original_ols=np.asarray(reference),
                                          archived_optimized=np.asarray(optimized),
                                          local_ols=fit[col].to_numpy())))
    pd.concat(rows).to_csv(OUT / 'controls.csv', index=False)
    metadata = {'input_sha256': digest(path), 'champion_sha256': digest(CHAMP),
                'features': {t: {g: feature_columns(t, g) for g in CONFIG['feature_sets']} for t in TARGETS}}
    (OUT / 'design.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')


def estimator(name, checkpoint):
    params = CONFIG['model_params'][name]
    seed = CONFIG['seed']
    if name == 'OLS':
        return LinearRegression()
    if name == 'SVR':
        return make_pipeline(StandardScaler(), SVR(**params))
    if name == 'LightGBM':
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=seed, n_jobs=2, **params)
    if name == 'CatBoost':
        from catboost import CatBoostRegressor
        return CatBoostRegressor(random_seed=seed, thread_count=2, **params)
    if name == 'XGBoost':
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=seed, n_jobs=2, **params)
    if name == 'TabPFN':
        from tabpfn import TabPFNRegressor
        return TabPFNRegressor(model_path=checkpoint, random_state=seed, **params)
    raise ValueError(name)


def run(name, checkpoint):
    if name == 'TabPFN' and (checkpoint is None or digest(checkpoint) != CHECKPOINT_SHA256):
        raise ValueError('TabPFN requires the archived Stage 6.1 v2 regression checkpoint')
    train = pd.read_parquet(CACHE / 'train.parquet')
    rows = []
    for fold, (_, dates) in WINDOWS.items():
        subset = train.loc[CONFIG['train_start']:dates[0] - DAY]
        test = pd.read_parquet(CACHE / f'{fold}.parquet')
        if not test.index.equals(dates) or subset.index.max() != dates[0] - DAY:
            raise ValueError('Incomplete training or prediction date coverage')
        for target, col in TARGETS.items():
            label = subset[col]
            level = label.mean()
            for group in CONFIG['feature_sets']:
                cols = feature_columns(target, group)
                model = estimator(name, checkpoint)
                model.fit(subset[cols].to_numpy(), label.to_numpy() / level)
                raw = model.predict(test[cols].to_numpy()) * level
                if not np.isfinite(raw).all():
                    raise ValueError(f'Non-finite predictions: {name} {fold} {target} {group}')
                rows.append(pd.DataFrame(dict(fold=fold, date=dates, target=target, features=group,
                                              prediction=np.maximum(0, raw))))
        print(name, fold, flush=True)
    pd.concat(rows).to_csv(OUT / f'daily_{name}.csv', index=False)
    packages = ['numpy', 'pandas', 'scipy', 'scikit-learn']
    if name in ('LightGBM', 'CatBoost', 'XGBoost', 'TabPFN'):
        packages.append(name.lower())
    env = {'python': platform.python_version(), 'packages': {p: version(p) for p in packages}}
    if name == 'TabPFN':
        import torch
        env.update(checkpoint_sha256=CHECKPOINT_SHA256, gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    (OUT / f'env_{name}.json').write_text(json.dumps(env, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', *CONFIG['model_params']])
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    else:
        run(args.action, args.checkpoint)
