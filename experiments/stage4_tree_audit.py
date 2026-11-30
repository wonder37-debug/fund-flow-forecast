"""Replay the historical and small-sample Stage 3 LightGBM settings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage3 import DEFAULT_DAILY, _fold_samples, feature_table, forecast_candidate, read_daily
from experiments.stage4 import END, ROOT
from src.evaluation import Fold
from src.models.baselines import DATE_COLUMN, TARGET_COLUMNS
from src.submission import SUBMISSION_DATES


def _tree_candidates():
    config = json.loads((ROOT / 'configs/stage3.json').read_text(encoding='utf-8'))
    candidate = next(row for row in config['candidates'] if row['id'] == 'lightgbm_relative_mae')
    model = candidate['model']
    overrides = json.loads((ROOT / 'configs/stage4_lightgbm.json').read_text(encoding='utf-8'))
    revised = candidate | {'model': model | {'params': model['params'] | overrides}}
    return {'historical': candidate, 'revised': revised}


def stage3_tree_audit(daily_path, output):
    variants = _tree_candidates()
    lookback = variants['historical']['model']['lookback_days']
    daily = read_daily(daily_path, END)
    examples = feature_table(daily, END, Path('data/cache/stage3-features'))
    training, future = _fold_samples(examples, daily, Fold(END, SUBMISSION_DATES, 'forecast'))
    training = training.loc[training[DATE_COLUMN].gt(END - pd.Timedelta(days=lookback))]
    exactly_120 = training.loc[training['horizon_day'].eq(30)]
    if len(exactly_120) != 120 or exactly_120[DATE_COLUMN].nunique() != 120:
        raise ValueError('Expected one known row per day at horizon 30 in the legacy 120-day lookback')
    rows = []
    for scope, dataset in [('stage3_native', training), ('one_row_per_day', exactly_120)]:
        for label, definition in variants.items():
            forecast, importance = forecast_candidate(dataset, future, definition)
            for target in TARGET_COLUMNS:
                rows.append(dict(scope=scope, variant=label, target=target, training_rows=len(dataset),
                                 label_days=dataset[DATE_COLUMN].nunique(), unique_forecast_values=forecast[target].nunique(),
                                 positive_gain_features=sum(row['importance'] > 0 for row in importance if row['target'] == target),
                                 forecast_std_cents=np.std(forecast[target])))
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--daily', type=Path, default=DEFAULT_DAILY)
    parser.add_argument('--output', type=Path, default=Path('data/cache/stage4/stage3_tree_audit.csv'))
    args = parser.parse_args()
    stage3_tree_audit(args.daily, args.output)


if __name__ == '__main__':
    main()
