"""Matched archive ablations and evaluation of new Stage 7 donor forecasts."""

import numpy as np
import pandas as pd

from experiments.stage4 import SAMPLE, summarize_fold
from experiments.stage7 import OUT, ROOT, TARGETS, WINDOWS, cash_cycle, shifted_windows
from experiments.stage7_offsets import EXT, monday_windows, new_windows
from experiments.stage7_volume import VolumeModel, reconciled
from src.features.calendar import build_calendar
from src.submission import write_submission

METRICS = ROOT / 'results/metrics'
SOURCES = {
    'chronos': ('chronos2/daily_backtest.csv', 'e6_target_specific_best', None),
    'prreg': ('ci_prreg/daily_backtest.csv', 'a5_prreg_resid_L14', None),
    'tabpfn': ('stage61/daily_predictions.csv', 'history_route_residual_ensemble4', None),
    'route': ('stage61/daily_predictions.csv', 'route_special', None),
    'softs': ('softs/daily_predictions.csv', 'groups_no_calendar', 'ensemble'),
    'softs_calendar': ('softs/daily_predictions.csv', 'groups', 'ensemble'),
    'tft': ('global_tft_followup/refit/daily.csv', 'tight', 'average'),
    'champion': ('reference_repair/daily_backtest.csv', 'repair_recent28_amount_scale_purchase', None),
    'itransformer': (
        'itransformer/multiseed_daily_backtest.csv',
        'a4_resid_periodic_nonorm_no_cross_target',
        'seed_avg',
    ),
}


FINALISTS = ('timesfm_direct_total_consensus50', 'diverse_halflevel_50')
DIAGNOSTICS = (
    'monthday_redeem',
    *FINALISTS,
    'hybrid',
    'standard_redeem25',
    'standard_shape25',
    'vintage_raw_50',
    'diverse_raw_50',
    'standard_standalone',
    'timesfm_direct_total_standalone',
)


def archive():
    parts = []
    for name, (path, model, seed) in SOURCES.items():
        d = pd.read_csv(METRICS / path).rename(columns={'report_date': 'date'})
        d = d[d.model.eq(model)]
        if seed:
            d = d[d.seed.astype(str).eq(seed)]
        d = d.loc[d.fold.isin(WINDOWS) & d.fold.ne('september'), ['date', 'fold', *TARGETS]]
        if len(d) != 333:
            raise ValueError(f'{name}: expected 333 archived forecasts, got {len(d)}')
        parts.append(d.assign(model=name))
    return pd.concat(parts, ignore_index=True)


def policies(base, donor):
    ratio = donor.mean(axis=0) / base.mean(axis=0)
    shape = donor / ratio
    return {
        'standalone': donor,
        'both25': 0.75 * base + 0.25 * donor,
        'purchase25': base + (donor - base) * [0.25, 0],
        'redeem25': base + (donor - base) * [0, 0.25],
        'shape25': base + (shape - base) * [0, 0.25],
        'level25': base * (1 + (ratio - 1) * [0, 0.25]),
    }


def evaluate(donors, windows, extra=False):
    truth = pd.read_parquet(ROOT / 'data/processed/daily.parquet').set_index('report_date')
    bases = pd.concat(
        [
            pd.read_csv(p)
            for p in (
                OUT / 'baseline.csv',
                OUT / 'shifted_baseline.csv',
                EXT / 'offset_baseline.csv',
                EXT / 'monday_baseline.csv',
            )
        ]
    )
    bases.date = pd.to_datetime(bases.date)
    donors.date = pd.to_datetime(donors.date)
    metrics, daily = [], []
    if extra:
        volume = VolumeModel(truth)
        cal = build_calendar(truth.index[0], WINDOWS['september'][1][-1]).set_index('report_date')
    for fold, (family, dates) in windows.items():
        base = (
            bases[bases.fold.eq(fold)].set_index('date', verify_integrity=True).loc[dates, TARGETS].to_numpy()
        )
        all_preds = {'hybrid': base}
        local = {}
        for name, frame in donors[donors.fold.eq(fold)].groupby('model'):
            values = frame.set_index('date', verify_integrity=True).loc[dates, TARGETS].to_numpy()
            local[name] = values
            all_preds.update({name + '_' + method: value for method, value in policies(base, values).items()})
        if set(local) != set(donors.model.unique()):
            raise ValueError(f'Incomplete donor coverage for {fold}')
        if extra:
            all_preds.update(research_policies(base, local))
            start = dates[0]
            levels = volume.predict(truth[truth.index < start], start)
            event = cal.loc[dates, ['is_holiday', 'is_makeup_workday']].any(axis=1)
            all_preds.update(reconciled(base, local, levels, event))
            original = cash_cycle(truth.loc[truth.index < start], dates, cal, business=False)
            all_preds['monthday_redeem'] = base + (original - base) * [0, 0.25]
        for name, values in all_preds.items():
            daily.append(pd.DataFrame(values, index=dates, columns=TARGETS).assign(fold=fold, model=name))
            if family != 'deploy':
                actual = truth.loc[dates, TARGETS].to_numpy()
                metrics.append(dict(fold=fold, family=family, model=name, **summarize_fold(actual, values)))
    return pd.DataFrame(metrics), pd.concat(daily).rename_axis('date').reset_index()


def research_policies(base, local):
    # Fixed ablations: hold target-month volume constant vs retaining part of the donor's level.
    result = {}
    for name, components in [
        ('vintage', ['standard', 'lag7']),
        ('diverse', ['standard', 'lag7', 'frequency', 'tenure']),
    ]:
        donor = np.mean([local[c] for c in components], axis=0)
        for mode, fraction in [('raw', 1), ('shape', 0), ('halflevel', 0.5)]:
            ratio = donor.mean(axis=0) / base.mean(axis=0)
            corrected = donor / ratio * (1 + fraction * (ratio - 1))
            for weight in [0.25, 0.5]:
                result[f'{name}_{mode}_{int(weight * 100)}'] = base + (corrected - base) * [0, weight]
    donors = [local[c] for c in ('standard', 'lag7', 'frequency', 'tenure')]
    shape = np.mean([d / d.mean(axis=0) for d in donors], axis=0)
    reference = base.mean(axis=0)
    donor_mean = np.mean([d.mean(axis=0) for d in donors], axis=0)
    for block in (7, 14):
        volumes = local[f'block{block}']
        block_shape = shape.copy()
        for k in range(0, len(base), block):
            rows = slice(k, k + block)
            # Only full weeks can be reconciled to a whole-week mean. Retain the monthly shape on the tail.
            if len(shape[rows]) == block:
                block_shape[rows] /= shape[rows].mean(axis=0)
        independent = block_shape * volumes
        result[f'temporal{block}_standalone'] = independent
        result[f'temporal{block}_redeem50'] = base + 0.5 * (independent - base) * [0, 1]
    for anchor in ['timesfm_direct_total', 'block7']:
        median = np.median([reference, donor_mean, local[anchor].mean(axis=0)], axis=0)
        result[anchor + '_consensus50'] = base + 0.5 * (shape * median - base) * [0, 1]
    return result


def save(metrics, daily, prefix):
    metrics.to_csv(EXT / f'{prefix}_folds.csv', index=False)
    metrics.groupby(['model', 'family']).mean(numeric_only=True).to_csv(EXT / f'{prefix}_summary.csv')
    if prefix in ('research', 'monday'):
        daily[daily.model.isin(DIAGNOSTICS)].to_csv(EXT / f'{prefix}_daily.csv', index=False)


if __name__ == '__main__':
    historical = {f: w for f, w in WINDOWS.items() if f != 'september'}
    save(*evaluate(archive(), historical), 'archive')
    fresh = pd.concat(
        [
            pd.read_csv(EXT / path)
            for path in ('chronos_gpu.csv', 'cohort_daily.csv', 'timesfm_daily.csv', 'timesfm_blocks.csv')
        ]
    )
    metrics, daily = evaluate(fresh, WINDOWS | shifted_windows() | new_windows(), extra=True)
    save(metrics, daily, 'research')
    monday = pd.concat(
        [
            pd.read_csv(EXT / path)
            for path in ('chronos_gpu_monday.csv', 'timesfm_daily_monday.csv', 'timesfm_blocks_monday.csv')
        ]
    )
    checks, preds = evaluate(monday, monday_windows(), extra=True)
    checks = checks[checks.model.isin(DIAGNOSTICS)]
    save(checks, preds, 'monday')
    control = checks[checks.model.eq('hybrid')].set_index('fold')
    for name in FINALISTS:
        result = checks[checks.model.eq(name)].set_index('fold')
        gain = result.cliff - control.cliff
        # Fixed direction and majority check on additional origins; keep original file independently.
        if (
            gain.mean() > 0
            and (gain > 0).sum() >= 2
            and result.linear_cliff.mean() > control.linear_cliff.mean()
        ):
            candidate = daily[daily.fold.eq('september') & daily.model.eq(name)]
            write_submission(
                candidate.rename(columns={'date': 'report_date'}),
                ROOT / f'results/submissions/stage7/{name}.csv',
                SAMPLE,
            )
        print(name, gain.round(2).to_dict())
