"""Single-factor follow-ups on the two mature-window nominees."""
import pandas as pd
import numpy as np

from experiments.chuanyu_model_transfer import CACHE, CONFIG, OUT, TARGETS, WINDOWS, estimator, feature_columns
from experiments.chuanyu_transfer_selection import metrics


def main():
    training = pd.read_parquet(CACHE / 'train.parquet')
    controls = pd.read_csv(OUT / 'controls.csv', parse_dates=['date'])
    records, scores = [], []
    for target, spec in CONFIG['followup'].items():
        name, group = spec['model'], spec['features']
        daily = pd.read_csv(OUT / f'daily_{name}.csv', parse_dates=['date'])
        daily = daily[(daily.features == group) & (daily.target == target)]
        for fold, (_, dates) in WINDOWS.items():
            sub = training.loc[:dates[0] - pd.Timedelta(days=1)]
            test = pd.read_parquet(CACHE / f'{fold}.parquet')
            base = controls.query('fold == @fold and target == @target').set_index('date').loc[dates]
            raw = daily.query('fold == @fold').set_index('date').loc[dates, 'prediction'].to_numpy()
            anchor = base.anchor.to_numpy()
            variants = {'direct': raw, 'anchor_level': raw * (anchor.sum() / raw.sum())}
            for label in ['without_rates', 'shallower']:
                cols = feature_columns(target, group)
                model = estimator(name, None)
                if label == 'without_rates':
                    cols = [c for c in cols if 'rate' not in c]
                else:
                    model.set_params(**spec['shallower'])
                y = sub[TARGETS[target]]
                model.fit(sub[cols].to_numpy(), y.to_numpy() / y.mean())
                variants[label] = np.maximum(0, model.predict(test[cols].to_numpy()) * y.mean())
            for label, pred in variants.items():
                records.append(pd.DataFrame(dict(target=target, fold=fold, date=dates, variant=label,
                                                 prediction=pred)))
                if fold != 'september':
                    actual = base.actual.to_numpy()
                    score = metrics(actual, pred)
                    scores.append(dict(target=target, fold=fold, variant=label, **score,
                                       delta=score['score'] - metrics(actual, anchor)['score']))
    pd.concat(records).to_csv(OUT / 'refinement_daily.csv', index=False)
    pd.DataFrame(scores).to_csv(OUT / 'refinement_folds.csv', index=False)


if __name__ == '__main__':
    main()
