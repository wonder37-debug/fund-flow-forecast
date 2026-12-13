"""Standalone training entry point. No archived forecast or score is read."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.cahe_learning import ForwardSearch, seasonal
from src.models.cahe_route_a import TARGETS
from src.submission import SUBMISSION_DATES, read_sample

ROOT = Path(__file__).resolve().parents[1]
EDA = ROOT / "results/eda/daily_activity.csv"
WARM = pd.date_range(end="2014-04-01", periods=6, freq="30D")


def read_history(raw):
    if raw is None:
        amounts = pd.read_csv(EDA, parse_dates=["report_date"]).set_index("report_date")[TARGETS]
    else:
        columns = ["report_date", "total_purchase_amt", "total_redeem_amt"]
        table = pd.read_csv(raw, usecols=columns, dtype={"report_date": str})
        table["report_date"] = pd.to_datetime(table.report_date, format="%Y%m%d")
        if table.isna().any().any():
            raise ValueError("Missing values in transaction data")
        amounts = table.groupby("report_date")[columns[1:]].sum().set_axis(TARGETS, axis=1)
    if (not amounts.index.equals(pd.date_range("2013-07-01", "2014-08-31"))
            or amounts.le(0).any().any() or not np.isfinite(amounts).all().all()):
        raise ValueError("Expected 427 complete days of positive historical totals")
    return amounts


def run(output, raw=None):
    if output.exists():
        raise FileExistsError(output)
    history = read_history(raw)
    search = ForwardSearch()
    for issue in [*WARM, *pd.date_range("2014-05-01", "2014-08-01", freq="MS")]:
        dates = pd.date_range(issue, periods=30)
        past = history.loc[history.index < issue]
        search.predict(past, seasonal(past, dates), actual=history.loc[dates])
        print("Completed", issue.date(), flush=True)
    bank, audit, _, _ = search.predict(history, seasonal(history, SUBMISSION_DATES))
    output.mkdir(parents=True)
    prediction = bank["hybrid"]
    path = output / "coursework_hybrid.csv"
    prediction.to_csv(path, header=False, date_format="%Y%m%d", lineterminator="\n")
    if read_sample(path) != 30:
        raise ValueError("Invalid submission")
    pd.DataFrame(audit).to_csv(output / "selection.csv", index=False, lineterminator="\n")
    trace = pd.concat({k: bank[k] for k in ("base", "hybrid_ridge", "hybrid_lgbm", "hybrid_cat",
                                            "hybrid")}, axis=1)
    trace.columns = ["_".join(pair) for pair in trace.columns]
    trace.rename_axis("date").to_csv(output / "trace.csv", lineterminator="\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Original user_balance_table.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.out, args.raw))
