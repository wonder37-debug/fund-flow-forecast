"""Train all members from raw competition data, including the historical calibration panels."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from experiments.deep_closeout import prepare_panel
from src.data.v3_history import load_daily
from src.models.v3_refit import refit


def origins():
    return [*pd.date_range("2014-05-01", "2014-08-01", freq="MS"),
            *pd.date_range("2014-06-21", periods=7, freq="7D"), pd.Timestamp("2014-09-01")]


def train(raw, output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    daily = load_daily(raw, pd.Timestamp("2014-08-31"))
    panel = prepare_panel(daily, device="cpu")
    for issue in origins():
        dates = pd.date_range(issue, periods=30)
        frame = refit(daily, panel, dates)
        frame.rename_axis("date").to_csv(output / f"{issue:%Y%m%d}.csv", lineterminator="\n")
        print("Refit", issue.date(), flush=True)
    return daily


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train(args.raw, args.output)
