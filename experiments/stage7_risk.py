"""Equal-date and level-shift sensitivity of the frozen Stage 7 finalists."""

import numpy as np
import pandas as pd

from experiments.stage4 import cliff_points
from experiments.stage7 import ROOT
from experiments.stage7_extension import EXT, FINALISTS


def run():
    daily = pd.concat(
        [pd.read_csv(EXT / f'{p}_daily.csv', parse_dates=['date']) for p in ('research', 'monday')]
    )
    history = pd.read_parquet(ROOT / 'data/processed/daily.parquet').set_index('report_date')
    origins, stress = [], []
    for fold, group in daily.groupby('fold'):
        pred = group.pivot(index='date', columns='model', values='redeem')
        base = pred.hybrid
        origin = pred.index[0]
        seen = history[history.index < origin].redeem
        row = {'fold': fold, 'start': origin, 'recent7_vs28': seen.tail(7).mean() / seen.tail(28).mean() - 1}
        for model in ['standard_standalone', 'timesfm_direct_total_standalone', *FINALISTS]:
            row[model + '_level_delta'] = pred[model].mean() / base.mean() - 1
        origins.append(row)
        if fold == 'september':
            continue
        for scale in [0.90, 1.0, 1.10]:
            # Sensitivity only: multiply historical observed redemption; purchase is identical for these policies.
            actual = history.loc[pred.index, 'redeem'].to_numpy() * scale
            score = 16.5 * cliff_points(np.abs(pred.to_numpy() / actual[:, None] - 1))
            benefits = pd.DataFrame(
                score - score[:, pred.columns.get_loc('hybrid'), None], index=pred.index, columns=pred.columns
            )
            stress.append(benefits.loc[:, [*FINALISTS, 'vintage_raw_50']].assign(fold=fold, scale=scale))
    pd.DataFrame(origins).to_csv(EXT / 'level_risk.csv', index=False)
    observed = pd.concat(stress).reset_index()
    observed['week'] = observed.date.dt.to_period('W').astype(str)
    unique_days = observed.drop(columns='fold').groupby(['scale', 'week', 'date']).mean().reset_index()
    unique_days.groupby(['scale', 'week'])[[*FINALISTS, 'vintage_raw_50']].mean().to_csv(
        EXT / 'stress_weeks.csv'
    )
    print(unique_days.groupby('scale')[[*FINALISTS, 'vintage_raw_50']].mean().round(2))


if __name__ == '__main__':
    run()
