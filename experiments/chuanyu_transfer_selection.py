"""Compare target-specific forecasts with the scored hybrid at identical origins."""
import hashlib
import json

import numpy as np
import pandas as pd

from experiments.chuanyu_model_transfer import CHAMP, CONFIG, OUT, SUB, TARGETS, WINDOWS
from experiments.stage4 import ROOT, cliff_points


def metrics(actual, pred):
    error = np.abs(pred / actual - 1)
    return dict(score=30 * cliff_points(error).mean(), bias=pred.sum() / actual.sum() - 1,
                bad_days=(error > 0.30).mean(), mape=error.mean(), mean_cents=pred.mean())


def load_predictions():
    keys = ['fold', 'date', 'target']
    controls = pd.read_csv(OUT / 'controls.csv')
    if controls.duplicated(keys).any():
        raise ValueError('Duplicate control rows')
    rows = []
    for name in CONFIG['model_params']:
        df = pd.read_csv(OUT / f'daily_{name}.csv')
        aligned = []
        for group in CONFIG['feature_sets']:
            sub = df.loc[df.features == group].merge(controls, on=keys, how='outer',
                                                     validate='one_to_one', indicator=True)
            if not sub._merge.eq('both').all() or not np.isfinite(sub.prediction).all():
                raise ValueError(f'Incomplete prediction panel: {name}/{group}')
            aligned.append(sub.drop(columns='_merge'))
        if sum(map(len, aligned)) != len(df):
            raise ValueError(f'Unexpected feature set in {name}')
        rows.append(pd.concat(aligned).assign(model=name))
    return controls, pd.concat(rows)


def summarize(folds, deploy):
    gate = CONFIG['gate']
    rows = []
    for key, g in folds.groupby(['target', 'model', 'features', 'anchor_weight']):
        target, model, features, weight = key
        m = g[g.fold.str.startswith('month_') & g.mature]
        w = g[g.fold.str.startswith('weekly_') & g.mature]
        aug = g[g.fold == 'month_2014-08'].iloc[0]
        if len(m) != 3 or len(w) != 2:
            raise ValueError('Incomplete mature folds')
        dep = deploy.loc[key]
        dm, dw = m.delta.mean(), w.delta.mean()
        delta_abs_bias = m.bias.abs().mean() - m.base_bias.abs().mean()
        wins = int((m.delta > 0).sum())
        ok = (dm > 0 and dw > 0 and wins >= gate['min_month_wins']
              and m.delta.min() >= gate['min_worst_month_delta']
              and delta_abs_bias <= gate['max_abs_bias_increase'])
        rows.append(dict(target=target, model=model, features=features, anchor_weight=weight,
                         mature_month_score=m.score.mean(), mature_week_score=w.score.mean(),
                         month_delta=dm, weekly_delta=dw, worst_month_delta=m.delta.min(), month_wins=wins,
                         monthly_abs_bias=m.bias.abs().mean(), delta_abs_bias=delta_abs_bias,
                         mature_month_bad_days=m.bad_days.mean(), mature_month_delta_sd=m.delta.std(),
                         rank_score=min(dm, dw), eligible=bool(ok), aug_score=aug.score, aug_delta=aug.delta,
                         aug_bias=aug.bias, sep_mean_change=dep.mean_change, sep_max_change=dep.max_change))
    return pd.DataFrame(rows).sort_values(['target', 'eligible', 'rank_score', 'anchor_weight', 'model', 'features'],
                                          ascending=[True, False, False, False, True, True])


def export_candidate(predictions, target, model, group, anchor_weight, destination):
    dep = predictions[(predictions.target == target) & (predictions.fold == 'september')
                      & (predictions.model == model) & (predictions.features == group)]
    dep = dep.set_index('date').sort_index()
    values = anchor_weight * dep.anchor + (1 - anchor_weight) * dep.prediction
    lines = []
    col = 1 if target == 'purchase' else 2
    for line in CHAMP.read_text().splitlines():
        fields = line.split(',')
        fields[col] = str(float(values.loc[pd.to_datetime(fields[0], format='%Y%m%d').strftime('%Y-%m-%d')]))
        lines.append(','.join(fields))
    path = destination / f'{target}_{model}_{group}_w{round(100*(1-anchor_weight))}.csv'
    path.write_bytes(('\n'.join(lines) + '\n').encode('ascii'))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    ledger = json.loads((ROOT / 'results/submissions/online_submissions.json').read_text(encoding='utf-8'))
    scores = {entry['online']['score'] for entry in ledger['submissions']
              if entry.get('csv_sha256') == digest and entry['online']['status'] == 'submitted'}
    if len(scores) > 1:
        raise ValueError(f'Conflicting submitted scores for {digest}')
    return dict(target=target, model=model, features=group,
                anchor_weight=anchor_weight, path=path.name,
                sha256=digest, online_score=next(iter(scores), None))


def main():
    _, predictions = load_predictions()
    keys = ['target', 'model', 'features', 'anchor_weight']
    folds, deployment = [], []
    for (target, model, features, fold), g in predictions.groupby(['target', 'model', 'features', 'fold']):
        for weight in CONFIG['anchor_weights']:
            pred = weight * g.anchor.to_numpy() + (1 - weight) * g.prediction.to_numpy()
            key = dict(target=target, model=model, features=features, anchor_weight=weight)
            if fold == 'september':
                deployment.append(dict(**key, mean_change=pred.sum()/g.anchor.sum()-1,
                                       max_change=np.max(np.abs(pred/g.anchor-1))))
                continue
            actual = g.actual.to_numpy()
            base = metrics(actual, g.anchor.to_numpy())
            measure = metrics(actual, pred)
            folds.append(dict(**key, fold=fold, mature=WINDOWS[fold][1][-1] <= pd.Timestamp('2014-07-31'),
                              **measure, base_score=base['score'], base_bias=base['bias'],
                              delta=measure['score']-base['score']))
    folds = pd.DataFrame(folds)
    folds.to_csv(OUT / 'fold_metrics.csv', index=False)
    summary = summarize(folds, pd.DataFrame(deployment).set_index(keys))
    summary.to_csv(OUT / 'comparison.csv', index=False)
    SUB.mkdir(parents=True, exist_ok=True)
    if hashlib.sha256(CHAMP.read_bytes()).hexdigest() != CONFIG['champion_sha256']:
        raise ValueError('Champion bytes changed')
    nominations = OUT / "nominations"
    nominations.mkdir(exist_ok=True)
    nominees, candidates = [], []
    for target in TARGETS:
        ranked = summary[(summary.target == target) & summary.eligible]
        if ranked.empty:
            continue
        # Nominate once using mature scores. No fallback to a runner-up after inspecting deployment.
        best = ranked.iloc[0]
        if abs(best.sep_mean_change) > CONFIG['gate']['max_deploy_mean_change']:
            continue
        nominees.append(export_candidate(predictions, target, best.model, best.features,
                                         best.anchor_weight, nominations))
    (OUT / 'nominations.json').write_text(json.dumps(nominees, indent=2)+'\n', encoding='utf-8')
    choice = CONFIG['research_candidate']
    selected = summary.set_index(keys).loc[(choice['target'], choice['model'], choice['features'], choice['anchor_weight'])]
    if not selected.eligible or abs(selected.sep_mean_change) > CONFIG['gate']['max_deploy_mean_change']:
        raise ValueError('Frozen research candidate no longer meets its mature or deployment criteria')
    candidates.append(export_candidate(predictions, choice['target'], choice['model'], choice['features'],
                                       choice['anchor_weight'], SUB))
    (OUT / 'candidates.json').write_text(json.dumps(candidates, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
