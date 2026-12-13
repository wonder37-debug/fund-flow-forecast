"""Reproduce the calendar shape follow-up from raw daily history only."""
import argparse
from pathlib import Path

import pandas as pd

from experiments.coursework_hybrid import WARM, read_history
from src.models.cahe_shape import ShapeSearch
from src.submission import SUBMISSION_DATES, read_sample


def run(out, raw=None, weekly=False):
    if out.exists():
        raise FileExistsError(out)
    history = read_history(raw)
    model = ShapeSearch()
    rolling = pd.date_range(end="2014-08-02", periods=7, freq="7D") if weekly else []
    choices, daily = [], []
    months = pd.date_range("2014-05-01", "2014-08-01", freq="MS")
    for issue in [*WARM, *months, *rolling, SUBMISSION_DATES[0]]:
        dates = pd.date_range(issue, periods=30)
        past = history.loc[history.index < issue]
        train = issue in WARM or issue in months
        bank, params = model.predict(past, dates, actual=history.loc[dates] if train else None)
        choices.extend(dict(issue=issue, **r) for r in params)
        if issue not in WARM:
            daily.extend(f.rename_axis("date").reset_index().assign(issue=issue, method=m)
                         for m, f in bank.items())
        print("Completed", issue.date(), flush=True)
    out.mkdir(parents=True)
    pd.DataFrame(choices).to_csv(out / "parameters.csv", index=False, lineterminator="\n")
    pd.concat(daily).to_csv(out / "predictions.csv", index=False, lineterminator="\n")
    for name, pred in bank.items():
        path = out / f"coursework_{name}.csv"
        pred.to_csv(path, header=False, date_format="%Y%m%d", lineterminator="\n")
        if read_sample(path) != 30:
            raise ValueError(f"Invalid output {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--weekly", action="store_true", help="Also evaluate seven overlapping 30-day windows")
    args = parser.parse_args()
    run(args.out, args.raw, args.weekly)
