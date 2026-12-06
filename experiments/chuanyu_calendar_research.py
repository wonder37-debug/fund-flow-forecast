"""Forward, non-overlapping cash-flow experiments. No September labels."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from experiments.chuanyu_model_transfer import estimator, feature_columns
from experiments.stage4 import ROOT, cliff_points
from src.models.calendar_residuals import DAY, forecasts
from src.models.chuanyu_optimized import build_clean_causal_chuanyu_features
from src.models.chuanyu_reconstructed import (
    P_COL, R_COL, PURCHASE_FEATURES_24, REDEEM_FEATURES_19,
    ChuanyuConfig, build_chuanyu_features, predict_chuanyu_window,
)

CFG = json.loads((ROOT/'configs/chuanyu_calendar_residuals.json').read_text(encoding='utf-8'))
OUT = ROOT/'results/metrics/chuanyu_calendar_residuals'
COLUMNS = {'purchase': P_COL, 'redeem': R_COL}


def windows(cfg):
    starts = pd.date_range(cfg['early_first'], periods=cfg['early_blocks'], freq=f"{cfg['horizon']}D")
    return [(panel, pd.date_range(start, periods=cfg['horizon']))
            for panel, items in [('early', starts), ('confirm', cfg['confirm']), ('diagnostic', [cfg['diagnostic']])]
            for start in items]


def bank_redeem(dates):
    if dates[0] == pd.Timestamp(CFG['diagnostic']):
        path = ROOT / 'results/metrics/chuanyu_model_transfer/controls.csv'
        fold = f'weekly_{dates[0]:%Y-%m-%d}'
        rows = pd.read_csv(path, parse_dates=['date']).query("fold == @fold and target == 'redeem'")
        return rows.set_index('date', verify_integrity=True).loc[dates, 'anchor'].to_numpy()
    path = ROOT / 'results/metrics/stage7/extension/offset_baseline.csv'
    fold = f'offset_{dates[0]:%Y-%m-%d}'
    bank = pd.read_csv(path, parse_dates=['date']).query('fold == @fold').set_index('date', verify_integrity=True)
    return bank.loc[dates, 'redeem'].to_numpy()


def control_ridge(train, test, cols, target):
    # PR #23 fits an unweighted scaler, including when the redeem loss downweights June.
    sc = StandardScaler()
    purchase = target == 'purchase'
    weights = None if purchase else np.where(train.index.month == 6, 0.25, 1)
    model = Ridge(alpha=5 if purchase else 10).fit(sc.fit_transform(train[cols].to_numpy(float)),
                                                   train[COLUMNS[target]], sample_weight=weights)
    return np.maximum(1, model.predict(sc.transform(test[cols].to_numpy(float))))


def feature_group(c):
    if 'rate' in c:
        return 'rates'
    if '%%%%' in c:
        return 'interaction'
    if 'onehot' in c:
        return 'weekday'
    if c.startswith('dis_'):
        return 'distance'
    return 'flags'


def late_forecasts(past, dates, *, include_ablations=True):
    labels = past[[P_COL, R_COL]]
    origin = dates[0] - DAY
    base = build_chuanyu_features(labels, cutoff=origin)
    ols = predict_chuanyu_window(labels, cutoff=origin, pred_dates=dates, config=ChuanyuConfig('ols'))
    controls = {'purchase': ols[P_COL].to_numpy(), 'redeem': bank_redeem(dates)}
    # Same one-row-per-target-date training design as #24. The monthly feature
    # generator has no access to observations in the month whose rows it builds.
    monthly = []
    for start in pd.date_range('2014-04-01', origin, freq='MS'):
        end = min(start + pd.offsets.MonthEnd(), origin)
        block = build_clean_causal_chuanyu_features(labels.loc[:start-DAY], cutoff=start-DAY)
        monthly.append(block.loc[start:end])
    x = pd.concat(monthly)
    x_test = build_clean_causal_chuanyu_features(labels, cutoff=origin).loc[dates]
    frames = {}
    for t, orig_cols in [('purchase', PURCHASE_FEATURES_24), ('redeem', REDEEM_FEATURES_19)]:
        anchor = controls[t]
        ridge = control_ridge(base.loc['2014-04-01':origin], base.loc[dates], orig_cols, t)
        values = {'champion': anchor, 'pr23': ridge if t == 'purchase' else .6*anchor + .4*ridge}
        cols = feature_columns(t, 'clean')
        exclusions = {'full': set(), **{f'drop_{k}': {k} for k in ['rates','interaction','weekday','distance','flags']},
                      'drop_rates_interaction': {'rates','interaction'},
                      'compact': {'distance','interaction','rates'}}
        if not include_ablations:
            exclusions = {'full': set()}
        for label, excluded in exclusions.items():
            kept = [c for c in cols if feature_group(c) not in excluded]
            y = labels.loc[x.index, COLUMNS[t]]
            model = estimator('LightGBM', None)
            model.fit(x[kept].to_numpy(float), y.to_numpy()/y.mean())
            values[f'lgb_{label}'] = np.maximum(0, model.predict(x_test[kept].to_numpy(float))*y.mean())
        values['pr24'] = .75*anchor+.25*values['lgb_full'] if t == 'purchase' else anchor
        frames[t] = values
    return frames


def score(y, pred):
    err = np.abs(pred / y - 1)
    return dict(score=30*cliff_points(err).mean(), bias=pred.sum()/y.sum()-1, bad_rate=(err>.30).mean(), nonpositive_days=int((pred <= 0).sum()))


def gate(metrics):
    result = []
    for target, g in metrics.groupby('target'):
        early = g.query("panel == 'early'").pivot(index=['origin','regime'], columns='model', values='score')
        delta = early[CFG['primary']] - early.weekday
        rules = CFG['gate']
        wins = int((delta > 0).sum())
        regimes = int((delta.groupby('regime').mean() > 0).sum())
        invalid = int(g[g.model.isin([CFG['primary'], 'challenge'])].nonpositive_days.sum())
        ok = not invalid and wins >= rules['early_min_wins'] and regimes >= rules['early_positive_regimes']
        checks = []
        for panel in ['confirm','diagnostic']:
            vals = g[g.panel == panel].pivot(index='origin', columns='model', values=['score','bias'])
            for ref in ['champion','pr23','pr24']:
                d = vals.score.challenge - vals.score[ref]
                b = vals.bias.challenge.abs().mean() - vals.bias[ref].abs().mean()
                passed = (d.min() >= rules['diagnostic_delta_floor'] if panel == 'diagnostic' else
                          (d.gt(0).sum() >= rules['late_min_wins_per_control']
                           and d.mean() >= rules['late_min_mean_delta'] and d.min() >= rules['late_worst_delta_floor']
                           and b <= rules['late_max_abs_bias_increase']))
                ok = ok and passed
                checks.append(dict(panel=panel, control=ref, wins=int(d.gt(0).sum()), mean_delta=float(d.mean()),
                                   minimum_delta=float(d.min()), abs_bias_increase=float(b), passed=bool(passed)))
        result.append(dict(target=target, nonpositive_challenger_days=invalid, early_wins=wins, early_positive_regimes=regimes, checks=checks,
                           passed=bool(ok)))
    return result


def ablations(folds):
    matched = folds[folds.model.str.startswith('lgb_')].pivot(
        index=['panel', 'origin', 'target'], columns='model', values='score')
    contrasts = pd.DataFrame(index=matched.index)
    for name in ['rates', 'weekday', 'distance', 'flags', 'interaction', 'rates_interaction']:
        contrasts[name] = matched.lgb_full - matched[f'lgb_drop_{name}']
    contrasts['full_minus_compact'] = matched.lgb_full - matched.lgb_compact
    contrasts['rates_x_interaction'] = (matched.lgb_full - matched.lgb_drop_rates
                                        - matched.lgb_drop_interaction + matched.lgb_drop_rates_interaction)
    return contrasts.reset_index()


def regime_summary(folds):
    keys = ['panel', 'origin', 'target']
    references = folds[folds.model.eq(np.where(folds.panel.eq('early'), 'weekday', 'champion'))]
    paired = folds.merge(references[keys + ['score']].rename(columns={'score': 'reference'}),
                         on=keys, validate='many_to_one')
    paired['delta'] = paired.score - paired.reference
    paired['abs_bias'] = paired.bias.abs()
    return paired.groupby(['panel', 'target', 'regime', 'model'], as_index=False).agg(
        origins=('origin', 'count'), mean_score=('score', 'mean'), mean_delta=('delta', 'mean'),
        worst_delta=('delta', 'min'), mean_abs_bias=('abs_bias', 'mean'))


def run():
    path = ROOT/'data/processed/daily.parquet'
    if hashlib.sha256(path.read_bytes()).hexdigest() != CFG['input_sha256']:
        raise ValueError('Unexpected processed data fingerprint')
    history = pd.read_parquet(path).set_index('report_date', verify_integrity=True).sort_index()
    history = history.loc[:'2014-08-31']
    rows = []
    for panel, dates in windows(CFG):
        origin = dates[0] - DAY
        past = history.loc[:origin]
        others = late_forecasts(past, dates) if panel != 'early' else {}
        for t in COLUMNS:
            recent = past[t].iloc[-28:].mean() / past[t].iloc[-56:-28].mean()
            lo, hi = CFG['regime_ratio']
            regime = 'growth' if recent > hi else 'decline' if recent < lo else 'stable'
            design, models = forecasts(past, dates, t, CFG)
            if others:
                models.update(others[t])
                w = CFG['challenger_share']
                models['challenge'] = (1-w)*models['champion']+w*models[CFG['primary']]
            for model, pred in models.items():
                if not np.isfinite(pred).all():
                    raise ValueError(f'Invalid forecast {model}/{t}/{origin}')
                rows.append(pd.DataFrame(dict(panel=panel, origin=origin, date=dates, target=t, model=model,
                                              group=design.group.to_numpy(), regime=regime, level_ratio=recent,
                                              actual=history.loc[dates,t].values, prediction=pred)))
    daily = pd.concat(rows, ignore_index=True)
    keys = ['panel','origin','target','model','regime']
    folds = pd.DataFrame([dict(zip(keys, k), **score(g.actual, g.prediction)) for k,g in daily.groupby(keys)])
    groupkeys = ['panel','target','group','model']
    groups = pd.DataFrame([dict(zip(groupkeys, k), days=len(g), origins=g.origin.nunique(),
                                actual_mean=g.actual.mean(), predicted_mean=g.prediction.mean(),
                                **score(g.actual, g.prediction)) for k,g in daily.groupby(groupkeys)])
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in [('daily',daily),('folds',folds),('date_types',groups),
                        ('ablation', ablations(folds)), ('regimes', regime_summary(folds))]:
        frame.to_csv(OUT/f'{name}.csv',index=False,lineterminator='\n')
    decision = gate(folds)
    (OUT/'gate.json').write_text(json.dumps(decision,indent=2)+'\n',encoding='utf-8')
    print([(d['target'],d['passed']) for d in decision])


if __name__ == '__main__':
    run()
