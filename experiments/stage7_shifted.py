"""Refit four shifted 30-day origins and verify an original-fold control."""
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stage7 import OUT, TARGETS, freeze, hybrid_values, purchase_ratios, shifted_windows
from experiments.stage52_members import collect


def main(path):
    bank = pd.read_csv(path, parse_dates=['date']) if path else collect()
    baseline = freeze(bank)
    ratios = purchase_ratios(bank)
    windows = shifted_windows() | {'month_2014-06': ('month', pd.date_range('2014-06-01', periods=30))}
    members = collect(windows)
    rows = []
    for fold, (_, dates) in windows.items():
        frame = members[members.fold.eq(fold)].set_index('date').loc[dates]
        pred = hybrid_values(frame, ratios, dates[0])
        if fold == 'month_2014-06':
            np.testing.assert_allclose(pred, baseline.loc[baseline.fold.eq(fold), TARGETS], rtol=1e-10)
        else:
            rows.append(pd.DataFrame(pred, columns=TARGETS).assign(date=dates, fold=fold))
    pd.concat(rows).to_csv(OUT / 'shifted_baseline.csv', index=False)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--members', type=Path)
    main(parser.parse_args().members)
