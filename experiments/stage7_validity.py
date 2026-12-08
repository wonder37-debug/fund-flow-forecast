"""Compare fixed historical criteria against file-bound scores; characterize issue-time support."""

import hashlib
import json
from itertools import combinations

import numpy as np
import pandas as pd

from experiments.stage4 import summarize_fold
from experiments.stage7 import ROOT, TARGETS, WINDOWS
from experiments.stage7_accounts import OUT
from experiments.stage7_offsets import EXT
from experiments.stage7_settlement import long_weekend_dates
from src.features.calendar import build_calendar

M = ROOT / 'results/metrics'
# Use only full, shared eleven-fold records. Original SOFTS GPU refit differs from its released original.
MATCHES = [
    ('masked_p_v1_r_hybrid', M / 'stage52/hybrid_fold_metrics.csv', 'masked_p_v1_r_hybrid'),
    ('v1_purchase_half', M / 'stage51/fold_metrics.csv', 'purchase_half'),
    ('gemini_v1', M / 'stage51/fold_metrics.csv', 'v1'),
    ('mixed_base_lgbm_leaf12', M / 'stage51/fold_metrics.csv', 'mixed_base_lgbm_leaf12'),
    ('champion_balance_scale', M / 'reference_repair/fold_metrics.csv', 'scored_balance'),
    ('itransformer_3seed', EXT / 'archive_folds.csv', 'itransformer_standalone'),
    ('softs_best', EXT / 'archive_folds.csv', 'softs_standalone'),
    ('tabpfn_ts', EXT / 'archive_folds.csv', 'tabpfn_standalone'),
    ('chronos2_best', EXT / 'archive_folds.csv', 'chronos_standalone'),
    ('ci_prreg_best', EXT / 'archive_folds.csv', 'prreg_standalone'),
    ('stage7_stage52_anchored', M / 'stage7/fold_metrics.csv', 'ens_stage52_anchored'),
    ('stage71_p_only_itransformer_w10', M / 'stage71/fold_metrics.csv', 'p_only_itransformer_w10'),
    (
        'stage7_timesfm_direct_total_consensus50',
        EXT / 'research_folds.csv',
        'timesfm_direct_total_consensus50',
    ),
]


def check_fold_metrics(frame, model):
    metrics = ['cliff', 'linear_cliff', 'weighted_mape', 'bad_day_rate']
    bad_rows, bad_cols = np.where(~np.isfinite(frame[metrics].to_numpy(dtype=float)))
    if len(bad_rows):
        raise ValueError(f'Invalid metric for {model}, {frame.fold.iloc[bad_rows[0]]}, {metrics[bad_cols[0]]}')


def relative_error(prediction, actual):
    return np.abs(prediction - actual) / actual


def rank_audit():
    scores = {
        r['id']: r
        for r in json.loads((ROOT / 'results/submissions/online_submissions.json').read_text())['submissions']
    }
    rows = []
    for key, path, model in MATCHES:
        q = pd.read_csv(path)
        d = q[(q.model == model) & q.family.isin(['month', 'weekly'])]
        expected = {(fold, family) for fold, (family, _) in WINDOWS.items() if family != 'deploy'}
        record = scores[key]
        if len(d) != len(expected) or set(zip(d.fold, d.family)) != expected:
            raise ValueError(f'Unmatched historical folds: {key}')
        if hashlib.sha256((ROOT / record['csv_path']).read_bytes()).hexdigest() != record['csv_sha256']:
            raise ValueError(f'Unexpected scored artifact: {key}')
        check_fold_metrics(d, key)
        for family, g in d.groupby('family'):
            rows.append(
                dict(
                    model=key,
                    family=family,
                    online=record['online']['score'],
                    **g[['cliff', 'linear_cliff', 'weighted_mape', 'bad_day_rate']].mean(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'rank_pairs_input.csv', index=False)
    stats = []
    added = {'chronos2_best', 'ci_prreg_best', 'stage7_stage52_anchored', 'stage71_p_only_itransformer_w10'}
    audit = pd.concat(
        [table[~table.model.isin(added)].assign(sample='original'), table.assign(sample='integrated_main')]
    )
    for (sample, family), g in audit.groupby(['sample', 'family']):
        for metric in ['cliff', 'linear_cliff', 'weighted_mape', 'bad_day_rate']:
            signal = g[metric] * (-1 if metric in ['bad_day_rate', 'weighted_mape'] else 1)
            signs = [
                np.sign(signal.iloc[i] - signal.iloc[j]) * np.sign(g.online.iloc[i] - g.online.iloc[j])
                for i, j in combinations(range(len(g)), 2)
            ]
            stats.append(
                {
                    'family': family,
                    'sample': sample,
                    'criterion': metric,
                    'n': len(g),
                    'spearman': signal.corr(g.online, method='spearman'),
                    'concordant': signs.count(1),
                    'discordant': signs.count(-1),
                    'tied': signs.count(0),
                    'proxy_winner': g.loc[signal.idxmax(), 'model'],
                }
            )
    pd.DataFrame(stats).to_csv(OUT / 'rank_audit.csv', index=False)


def compare_ledger_holidays():
    source = pd.read_csv(M / 'ledger_bottom_up/daily_backtest.csv', parse_dates=['report_date'])
    source = source.set_index(['fold', 'model', 'report_date'], verify_integrity=True).sort_index()
    local = pd.read_csv(OUT / 'settlement_daily.csv', parse_dates=['date'])
    local = local.set_index(['fold', 'model', 'date'], verify_integrity=True).sort_index()
    mask = long_weekend_dates(build_calendar('2013-07-01', '2014-10-07').set_index('report_date'))
    logs = []
    for fold, (family, dates) in WINDOWS.items():
        if family == 'deploy':
            continue
        parent = local.loc[(fold, 'hybrid'), TARGETS].loc[dates].to_numpy()
        without = source.loc[(fold, 'm2e_accounting_cohorts_turnover')].loc[dates]
        with_holiday = source.loc[(fold, 'm3e_full_bottom_up')].loc[dates]
        actual = without[['purchase_actual', 'redeem_actual']].to_numpy()
        ratio = with_holiday[TARGETS].to_numpy() / without[TARGETS].to_numpy()
        forecasts = {
            'hybrid': parent,
            'ledger_holiday_ratio': parent * np.where(mask.loc[dates].to_numpy()[:, None], ratio, 1),
            'long_weekend_settlement': local.loc[(fold, 'long_weekend_settlement'), TARGETS]
            .loc[dates]
            .to_numpy(),
        }
        for name, pred in forecasts.items():
            logs.append(dict(fold=fold, family=family, model=name, **summarize_fold(actual, pred)))
    pd.DataFrame(logs).to_csv(OUT / 'ledger_holiday_folds.csv', index=False)


def support():
    daily = pd.read_parquet(ROOT / 'data/processed/daily.parquet').set_index('report_date')
    starts = pd.read_csv(EXT / 'level_risk.csv', parse_dates=['start'])
    cal = build_calendar(daily.index.min(), '2014-09-30').set_index('report_date')
    rows = []
    # Include Sep 2013 as an event-season analogue, separate from the 27 Stage 5.2 origins.
    starts = pd.concat(
        [
            starts[['fold', 'start']],
            pd.DataFrame([{'fold': 'prior_september', 'start': pd.Timestamp('2013-09-01')}]),
        ]
    )
    for fold, start in starts.itertuples(index=False):
        hist = daily.loc[: start - pd.Timedelta(days=1)]
        dates = pd.date_range(start, periods=(start.days_in_month if fold.startswith('month_') else 30))
        future = cal.loc[dates]
        recent = hist.tail(28)
        rows.append(
            {
                'fold': fold,
                'origin': start,
                'holidays': int(future.is_holiday.sum()),
                'makeup': int(future.is_makeup_workday.sum()),
                'near_national': int((future.is_pre_holiday & future.next_holiday.eq('national_day')).sum()),
                'monday_first': int(start.weekday() == 0 and start.day == 1),
                'consume_share': recent.consume_amt.sum() / recent.redeem.sum(),
                'bank_purchase_share': recent.purchase_bank_amt.sum() / recent.purchase.sum(),
                'card_transfer_share': recent.tftocard_amt.sum() / recent.transfer_amt.sum(),
                'yield7': recent.mfd_7daily_yield.iloc[-1],
                'shibor': recent.Interest_1_W.dropna().iloc[-1],
                'new_users': recent.first_observed_users.mean(),
                'balance': recent.tBalance.mean(),
                'redeem_pulse': recent.redeem.tail(7).mean() / recent.redeem.mean() - 1,
            }
        )
    pd.DataFrame(rows).to_csv(OUT / 'origin_support.csv', index=False)
    truth = daily
    d = pd.concat([pd.read_csv(EXT / f'{p}_daily.csv', parse_dates=['date']) for p in ('research', 'monday')])
    d = d[(d.fold != 'september') & d.model.isin(['hybrid', 'timesfm_direct_total_consensus50'])]
    # Every monotone scoring curve is a nonnegative mixture of threshold successes.
    cdf = []
    for (fold, m), g in d.groupby(['fold', 'model']):
        error = relative_error(g.redeem.to_numpy(), truth.loc[g.date, 'redeem'].to_numpy())
        for threshold in np.arange(1, 31) / 100:
            cdf.append(
                {
                    'fold': fold,
                    'model': m,
                    'threshold': threshold,
                    'success_rate': (error <= threshold).mean(),
                }
            )
    pd.DataFrame(cdf).to_csv(OUT / 'redeem_thresholds.csv', index=False)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    rank_audit()
    support()
    compare_ledger_holidays()
