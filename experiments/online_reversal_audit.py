"""Post-submission diagnosis of three frozen policies on observed history."""
import hashlib
import json
import subprocess
from io import BytesIO

import numpy as np
import pandas as pd

from experiments.chuanyu_calendar_research import late_forecasts
from experiments.stage4 import ROOT, cliff_points
from src.evaluation import TARGET_WEIGHTS
from src.features.calendar import build_calendar

from src.models.chuanyu_reconstructed import (ChuanyuConfig, P_COL, R_COL, PURCHASE_FEATURES_24, predict_chuanyu_window)

CFG = json.loads((ROOT / 'configs/online_reversal_audit.json').read_text(encoding='utf-8'))
OUT = ROOT / 'results/metrics/online_reversal_audit'
METRICS = ROOT / 'results/metrics'
MODELS = {'Ctrl1': 'pr23', 'Ctrl2': 'pr23', 'LightGBM_w25': 'pr24'}
COMPONENTS = {'purchase': ['purchase_bank_amt', 'purchase_bal_amt', 'share_amt'],
              'redeem': ['consume_amt', 'tftobal_amt', 'tftocard_amt']}
DAY = pd.Timedelta(days=1)


def reference_windows():
    controls = pd.read_csv(METRICS / 'chuanyu_model_transfer/controls.csv')
    tree = pd.read_csv(METRICS / 'chuanyu_model_transfer/daily_LightGBM.csv').query("features == 'clean'")
    controls = controls.query("fold != 'september'").merge(tree, on=['date', 'fold', 'target'], validate='one_to_one')
    path = 'results/metrics/chuanyu_generalization/daily_backtest.csv'
    blob = subprocess.check_output(['git', 'show', f"{CFG['upstream_pr23']}:{path}"], cwd=ROOT)
    prev = pd.read_csv(BytesIO(blob))
    out = []
    for method, target in CFG['comparisons'].items():
        subset = controls[controls.target.eq(target)].copy()
        if method == 'LightGBM_w25':
            subset['candidate'] = .75 * subset.anchor + .25 * subset.prediction
        else:
            key = 'ctrl1_p_only_ridge5P_s52R' if method == 'Ctrl1' else 'ctrl2_r_only_chP_gen1R'
            previous = prev.query('model == @key').rename(columns={'report_date': 'date', target: 'candidate'})
            subset = subset.merge(previous[['date', 'fold', 'candidate', target + '_actual']],
                                  on=['date', 'fold'], validate='one_to_one')
            np.testing.assert_array_equal(subset.actual, subset[target + '_actual'])
        subset['panel'] = np.where(subset.fold.str.startswith('weekly'), 'old_weekly', 'old_month')
        out.append(subset.assign(method=method)[['panel','fold','date','target','method','actual','anchor','candidate']])
    return pd.concat(out, ignore_index=True)


def collect(history):
    parts = [reference_windows()]
    previous = pd.read_csv(METRICS / 'chuanyu_calendar_residuals/daily.csv').query("panel == 'confirm'")
    for start in CFG['additional_origins']:
        dates = pd.date_range(start, periods=CFG['horizon'])
        forecasts = late_forecasts(history.loc[:dates[0] - DAY], dates, include_ablations=False)
        for method, target in CFG['comparisons'].items():
            preds = forecasts[target]
            parts.append(pd.DataFrame(dict(panel='cold_april' if start == CFG['cold_start'] else 'offset23',
                                           fold='offset_'+start, date=dates.strftime('%Y-%m-%d'),
                                           target=target, method=method, actual=history.loc[dates, target].values,
                                           anchor=preds['champion'], candidate=preds[MODELS[method]])))
    for method, target in CFG['comparisons'].items():
        data = previous[previous.target.eq(target)].pivot(index=['date', 'origin', 'actual'],
                                                           columns='model', values='prediction').reset_index()
        data['fold'] = 'offset_' + (pd.to_datetime(data.origin) + DAY).dt.strftime('%Y-%m-%d')
        parts.append(data.assign(panel='prior_offset8', method=method, target=target, anchor=data.champion,
                                 candidate=data[MODELS[method]])[parts[0].columns])
    daily = pd.concat(parts, ignore_index=True)
    if daily.duplicated(['fold','date','method']).any() or daily.date.max() > CFG['history_end']:
        raise ValueError('Repeated observations or hidden dates')
    for (_, target), part in daily.groupby(['method','target']):
        np.testing.assert_array_equal(part.actual, history.loc[pd.to_datetime(part.date), target])
    return daily


def attribute(group):
    y, a, b = (group[c].to_numpy(float) for c in ['actual','anchor','candidate'])
    if min(a.mean(), b.mean(), y.min()) <= 0:
        raise ValueError('Level-shape attribution requires positive means and actual amounts')
    def points(forecast):
        return 30 * cliff_points(np.abs(forecast / y - 1))
    old, new = points(a), points(b)
    level_only, shape_only = points(a * (b.mean()/a.mean())), points(b * (a.mean()/b.mean()))
    scale = TARGET_WEIGHTS[group.target.iloc[0]]
    delta = (new-old)*scale
    level = .5 * (level_only-old + new-shape_only)*scale
    shape = .5 * (shape_only-old + new-level_only)*scale
    np.testing.assert_allclose(level+shape, delta, atol=1e-12)
    return group.assign(weighted_delta=delta, level_effect=level, shape_effect=shape,
                        entering=(new > 0) & (old == 0), leaving=(old > 0) & (new == 0),
                        anchor_bias=a.mean()/y.mean()-1, candidate_bias=b.mean()/y.mean()-1)


def event_groups(index):
    cal = build_calendar(index[0], index[-1]).set_index('report_date')
    holiday = cal.is_holiday
    before = holiday.shift(-1, fill_value=False) | holiday.shift(-2, fill_value=False)
    after = holiday.shift(1, fill_value=False) | holiday.shift(2, fill_value=False)
    group = np.select([holiday, cal.is_makeup_workday, before, after,
                       (index.days_in_month-index.day) < 3],
                      ['holiday','makeup','before','after','month_end'], default='ordinary')
    return pd.Series(group, index=index, name='kind')


def event_pairs(history):
    groups = event_groups(history.index)
    amounts = history[['purchase', 'redeem', *COMPONENTS['purchase'], *COMPONENTS['redeem']]].copy()
    for target, channels in COMPONENTS.items():
        amounts[target + '_unallocated'] = amounts[target] - amounts[channels].sum(axis=1)
    n = CFG['weekday_history_days']
    lag = CFG['placebo_lag_days']*DAY
    rows = []
    for _, episode in groups.groupby(groups.ne(groups.shift()).cumsum()):
        start, kind = episode.index[0], episode.iloc[0]
        if start < pd.Timestamp(CFG['event_start']) or kind == 'ordinary':
            continue
        def anchor(at, dates):
            hist = amounts.loc[at-n*DAY:at-DAY]
            if len(hist) != n:
                raise ValueError('Incomplete pre-episode reference')
            return hist.groupby(hist.index.weekday).mean().loc[dates.weekday].set_axis(episode.index)
        dates = episode.index
        expected = anchor(start, dates)
        placebo = anchor(start-lag, dates-lag)
        actual = amounts.loc[dates]
        prior = amounts.loc[dates-lag].set_axis(dates)
        for target, channels in COMPONENTS.items():
            for channel in [target, *channels, target+'_unallocated']:
                real = (actual[channel]-expected[channel])/expected[target]
                matched = (prior[channel]-placebo[channel])/placebo[target]
                rows.append(pd.DataFrame(dict(episode=start, kind=kind, date=dates, placebo_date=dates-lag,
                                              placebo_kind=groups.loc[dates-lag].values, target=target, channel=channel,
                                              departure=real.values, placebo_departure=matched.values,
                                              paired_departure=(real-matched).values)))
    return pd.concat(rows, ignore_index=True)


def business_months(history):
    rows = []
    for month, frame in history.groupby(history.index.to_period('M')):
        for target, channels in COMPONENTS.items():
            total = frame[target].sum()
            count = frame[target+'_users'].sum()
            rows.append(dict(month=str(month), target=target, days=len(frame), mean_daily=total/len(frame),
                             positive_user_days=count, mean_daily_positive_users=count/len(frame),
                             cents_per_positive_user_day=total/count,
                             **{name:frame[name].sum()/total for name in channels}))
    return pd.DataFrame(rows)


def champion_diagnostics(history, daily):
    rows = []
    for start in CFG['additional_origins']:
        fold = 'offset_'+start
        dates = pd.date_range(start, periods=CFG['horizon'])
        cutoff = dates[0] - DAY
        config = ChuanyuConfig('without_periodic_rates', purchase_features=tuple(
            c for c in PURCHASE_FEATURES_24 if 'rate' not in c))
        if len(config.purchase_features) != 22:
            raise ValueError('Unexpected Chuanyu rate feature family')
        reduced = predict_chuanyu_window(history.loc[:cutoff, [P_COL, R_COL]], cutoff=cutoff,
                                         pred_dates=dates, config=config)[P_COL].to_numpy()
        for method, target in [('Ctrl1','purchase'), ('Ctrl2','redeem')]:
            data = daily.query('fold == @fold and method == @method').sort_values('date')
            np.testing.assert_array_equal(data.date, dates.strftime('%Y-%m-%d'))
            anchor = data.anchor.to_numpy()
            # Whole predicted path is available when the forecast is issued.
            shift = np.concatenate([np.roll(anchor[i:i+7], 1) for i in range(0,len(anchor),7)])
            models = dict(original=anchor, constant_level=np.full(len(anchor),anchor.mean()), rotated=shift)
            if target == 'purchase':
                models['ols_without_rates'] = reduced
            for name, vector in models.items():
                points = 30 * cliff_points(abs(vector/data.actual.values-1))
                rows.append(pd.DataFrame(dict(fold=fold, date=data.date.values, target=target, model=name,
                                              actual=data.actual.values, prediction=vector, target_points=points)))
    return pd.concat(rows,ignore_index=True)


def forward_signs(daily, folds):
    # Compare like origins only, and restrict history to completed disjoint horizons.
    rows = []
    limits = daily.groupby(['panel','fold']).date.agg(['min','max'])
    for (panel, method), group in folds[folds.panel.isin(['old_month','offset23'])].groupby(['panel','method']):
        group = group.set_index('fold').join(limits.loc[panel]).sort_values('min')
        for fold, current in group.iterrows():
            prior = group[group['max'] < current['min']]
            if prior.empty:
                continue
            rows.append(dict(panel=panel, method=method, fold=fold, start=current['min'],
                             latest_history=prior['max'].max(), completed=len(prior), prior_mean_delta=prior.delta.mean(),
                             predicted_win=bool(prior.delta.mean()>0), actual_win=bool(current.delta>0),
                             realized_delta=current.delta))
    return pd.DataFrame(rows)


def main():
    path = ROOT/'data/processed/daily.parquet'
    if hashlib.sha256(path.read_bytes()).hexdigest() != CFG['input_sha256']:
        raise ValueError('Historical daily data fingerprint differs')
    history = pd.read_parquet(path).set_index('report_date',verify_integrity=True).sort_index().loc[:CFG['history_end']]
    if not history.index.equals(pd.date_range(history.index[0], history.index[-1])):
        raise ValueError('Incomplete daily calendar')
    keys = ['panel','fold','method','target']
    daily = pd.concat([attribute(g) for _,g in collect(history).groupby(keys)],ignore_index=True)
    daily['kind'] = event_groups(history.index).loc[pd.to_datetime(daily.date)].to_numpy()
    date_scores = daily.groupby(['panel','method','fold','kind'], as_index=False).agg(
        days=('date','size'), sum_delta=('weighted_delta','sum'))
    date_scores['fold_days'] = date_scores.groupby(['panel','method','fold']).days.transform('sum')
    date_scores['contribution_to_fold'] = date_scores.sum_delta / date_scores.fold_days
    folds = daily.groupby(keys,as_index=False).agg(
        days=('date','size'), delta=('weighted_delta','mean'), level=('level_effect','mean'),
        shape=('shape_effect','mean'), entering_days=('entering','sum'), leaving_days=('leaving','sum'),
        anchor_bias=('anchor_bias','first'), candidate_bias=('candidate_bias','first'))
    summary = folds.groupby(['panel','method'],as_index=False).agg(
        windows=('fold','size'), wins=('delta',lambda x:int((x>0).sum())), mean_delta=('delta','mean'),
        min_delta=('delta','min'), max_delta=('delta','max'), level=('level','mean'), shape=('shape','mean'))
    events = event_pairs(history)
    episodes = []
    for subset, data in [('all', events), ('ordinary_placebo', events[events.placebo_kind.eq('ordinary')])]:
        per = data.groupby(['kind','episode','target','channel'],as_index=False).agg(
            days=('date','size'), mean_departure=('departure','mean'), mean_placebo=('placebo_departure','mean'),
            mean_paired=('paired_departure','mean'))
        episodes.append(per.assign(subset=subset))
    members = pd.read_csv(METRICS/'stage52/fold_metrics.csv')
    members = members[members.model.isin(['catboost','lgbm_amount','nlinear','minisofts','v1'])].pivot(
        index=['family','fold'],columns='model',values='redeem_cliff')
    members['v1_minus_member_average'] = members.v1-members[['catboost','lgbm_amount','nlinear','minisofts']].mean(axis=1)
    members['v1_minus_best_single'] = members.v1-members[['catboost','lgbm_amount','nlinear','minisofts']].max(axis=1)
    OUT.mkdir(parents=True,exist_ok=True)
    for name, data in [('daily',daily),('folds',folds),('rank_summary',summary),('date_scores',date_scores), ('event_days',events),
                       ('event_episodes',pd.concat(episodes)),('business_months',business_months(history)),
                       ('stage52_members',members.reset_index()), ('reference_diagnostics',champion_diagnostics(history,daily)),
                       ('forward_signs',forward_signs(daily,folds))]:
        data.to_csv(OUT/f'{name}.csv',index=False,lineterminator='\n')


if __name__ == '__main__':
    main()
